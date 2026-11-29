#!/usr/bin/env python3
"""Read-only no-fit audit of completed 1,522-record selection outputs.

Recomputes statistics from saved predictions, reconstructs frozen membership,
and replays Optuna ask/tell from stored scores without fitting any model.
Only audit reports are written; research outputs are never changed.
"""
from __future__ import annotations
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
import hashlib
import importlib.metadata
import json
import platform
import traceback
from pathlib import Path
import joblib
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

optuna.logging.set_verbosity(optuna.logging.ERROR)
TOL = 1e-12
CONTEXTS = ["full"] + [f"outer_{i}" for i in range(1, 6)]
PENALTIES = ("gamma", "reg_alpha", "reg_lambda")
SPACE = {
    "n_estimators": [50, 2000], "max_depth": [1, 10],
    "learning_rate": [0.001, 0.3], "min_child_weight": [0.001, 30.0],
    "gamma": [0.0, 10.0], "reg_alpha": [0.0, 30.0],
    "reg_lambda": [0.0, 50.0], "subsample": [0.4, 1.0],
    "colsample_bytree": [0.33, 1.0], "max_bin": [64, 128, 256],
}

class Pending(Exception):
    pass

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path):
    path = Path(path)
    if not path.exists():
        raise Pending(str(path))
    return json.loads(path.read_text())

class Audit:
    def __init__(self):
        self.checked = 0
        self.failures, self.pending = [], []
        self.contexts, self.hashes = {}, {}
    def check(self, condition, message, detail=None):
        self.checked += 1
        if not bool(condition):
            self.failures.append({"check": message, "detail": detail})
    def close(self, actual, expected, message, tol=TOL):
        self.check(np.allclose(actual, expected, rtol=0, atol=tol, equal_nan=True), message)
    def keep_hash(self, path, base):
        self.hashes[str(Path(path).relative_to(base))] = sha(path)

def canonical(params):
    return dict(n_estimators=100, max_depth=6, learning_rate=.3,
                min_child_weight=1., gamma=0., reg_alpha=0., reg_lambda=1.,
                subsample=1., colsample_bytree=1., max_bin=256) | params

def independent_anchors(initial, grid):
    p = canonical(initial)
    return [
        ("inherited51", p),
        ("default", canonical({})),
        ("historical_grid", canonical(grid)),
        ("shallow_regularized", p | dict(n_estimators=600, max_depth=2,
         learning_rate=.025, min_child_weight=5., gamma=0., reg_alpha=.5, reg_lambda=5.)),
        ("stump_additive", p | dict(n_estimators=1000, max_depth=1,
         learning_rate=.02, min_child_weight=1., gamma=0., reg_alpha=0.,
         reg_lambda=1., subsample=1., colsample_bytree=1.)),
        ("depth3_unbagged", p | dict(n_estimators=400, max_depth=3,
         learning_rate=.03, min_child_weight=1., gamma=0., reg_alpha=0.,
         reg_lambda=1., subsample=1., colsample_bytree=1.)),
        ("slow_regularized", p | dict(n_estimators=1500, max_depth=3,
         learning_rate=.008, min_child_weight=10., gamma=.1, reg_lambda=5.)),
        ("inherited_without_gamma", p | dict(gamma=0.)),
    ]

def independent_suggest(trial):
    p = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 2000, log=True),
        "max_depth": trial.suggest_int("max_depth", 1, 10),
        "learning_rate": trial.suggest_float("learning_rate", .001, .3, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", .001, 30., log=True),
        "subsample": trial.suggest_float("subsample", .4, 1.),
        "colsample_bytree": trial.suggest_float("colsample_bytree", .33, 1.),
        "max_bin": trial.suggest_categorical("max_bin", [64, 128, 256]),
    }
    for name in PENALTIES:
        zero = trial.suggest_categorical(name + "_zero", [False, True])
        positive = trial.suggest_float(name + "_positive", 1e-8, SPACE[name][1], log=True)
        p[name] = 0. if zero else positive
    return canonical(p)

def independent_anchor_trial(row):
    p, values, distributions = row["params"], {}, {}
    for name in ("n_estimators", "max_depth", "learning_rate", "min_child_weight", "subsample", "colsample_bytree"):
        v = p[name]
        low, high = min(SPACE[name][0], v), max(SPACE[name][1], v)
        values[name] = v
        if name in ("n_estimators", "max_depth"):
            distributions[name] = optuna.distributions.IntDistribution(int(low), int(high), log=name == "n_estimators")
        else:
            distributions[name] = optuna.distributions.FloatDistribution(float(low), float(high), log=name in ("learning_rate", "min_child_weight"))
    values["max_bin"] = p["max_bin"]
    distributions["max_bin"] = optuna.distributions.CategoricalDistribution(SPACE["max_bin"])
    for name in PENALTIES:
        zero = p[name] == 0.
        positive = 1e-8 if zero else p[name]
        values[name + "_zero"] = zero
        values[name + "_positive"] = positive
        distributions[name + "_zero"] = optuna.distributions.CategoricalDistribution([False, True])
        distributions[name + "_positive"] = optuna.distributions.FloatDistribution(min(1e-8, positive), max(SPACE[name][1], positive), log=True)
    return optuna.trial.create_trial(params=values, distributions=distributions,
                                    value=row["mean_cv_auc"], state=optuna.trial.TrialState.COMPLETE)

def independent_youden(y, p):
    fpr, tpr, threshold = roc_curve(y, p, drop_intermediate=False)
    finite = np.isfinite(threshold)
    score = tpr - fpr
    best = score[finite].max()
    return float(threshold[finite & np.isclose(score, best, atol=TOL, rtol=0)].min())

def audit_context(a, project, d, held, name, seed, features, labs, inner, repeated, replay):
    formal = project / "formal"
    folder = formal / "analysis/selection" / name
    fail_before = len(a.failures)
    protocol = read(folder / "selection_protocol.json")
    a.check(protocol["context"] == name and protocol["algorithm"] == "XGBoost", name + ": context/family")
    a.check(protocol["seed"] == seed, name + ": seed")
    a.check(protocol["candidate_features"] == features, name + ": all51features")
    a.check(protocol["data_sha256"] == sha(formal / "input/cohort_observed.csv"), name + ": newcohorthash")
    current = read(formal / "analysis/benchmark/checkpoints" / name / "XGBoost/complete.json")
    grid = read(formal / "analysis/benchmark/checkpoints" / name / "XGBoost/grid_best.json")
    a.check(protocol["initial_params"] == current["params"], name + ": fresh51parameters")
    a.check(protocol["grid_params"] == grid["params"], name + ": freshgridparameters")
    for relative, digest in protocol["provenance"]["file_sha256"].items():
        a.check(sha(formal / relative) == digest, name + ": sourcehash " + relative)
    for package, version in protocol["provenance"]["packages"].items():
        a.check(importlib.metadata.version(package) == version, name + ": package " + package)
    a.check(protocol["provenance"]["python"] == platform.python_version(), name + ": pythonversion")
    cache = folder / "prepared_folds.joblib"
    if not cache.exists():
        raise Pending(str(cache))
    folds = joblib.load(cache)
    a.check(len(folds) == 15, name + ": exactly15folds")
    coverage = np.zeros((3, len(d)), dtype=int)
    expected_folds = []
    for repeat in range(1, 4):
        ref = (inner[inner.context == name].set_index("patient_id").inner_fold if repeat == 1
               else repeated[repeated["repeat"] == repeat].set_index("patient_id").fold)
        a.check(ref.index.is_unique, name + f": repeat{repeat} uniqueassignment")
        fold_id = d.patient_id.map(ref)
        a.check(fold_id.notna().all(), name + f": repeat{repeat} assignmentcoverage")
        for j in range(1, 6):
            tr, va = np.flatnonzero(fold_id != j), np.flatnonzero(fold_id == j)
            expected_folds.append((repeat - 1, j, tr, va))
    for f, (r, j, tr, va) in zip(folds, expected_folds):
        x, yx, z, yz, ix, model_seed, repeat = f
        a.check(repeat == r and model_seed == seed + 1000*r + j - 1, name + f": fold{r*5+j} seed")
        a.check(np.array_equal(ix, va), name + f": fold{r*5+j} exactevalindices")
        a.check(np.array_equal(x.index, tr) and np.array_equal(z.index, va), name + f": fold{r*5+j} matricesalign")
        a.check(list(x.columns) == features and list(z.columns) == features, name + f": fold{r*5+j} featureexclusion")
        a.check(np.array_equal(yx, d.y.to_numpy()[tr]) and np.array_equal(yz, d.y.to_numpy()[va]), name + f": fold{r*5+j} labelalignment")
        a.check(not set(d.iloc[tr].patient_key) & set(d.iloc[va].patient_key), name + f": fold{r*5+j} keyseparation")
        a.check(set(np.unique(yx)) == {0, 1} and set(np.unique(yz)) == {0, 1}, name + f": fold{r*5+j} classsupport")
        for mat, indices in [(x, tr), (z, va)]:
            raw = d.iloc[indices][labs].to_numpy()
            observed = np.isfinite(raw)
            a.check(np.isfinite(mat.to_numpy()).all(), name + f": fold{r*5+j} finiteinputs")
            a.check(np.array_equal(mat[labs].to_numpy()[observed], raw[observed]), name + f": fold{r*5+j} observedvaluespreserved")
        coverage[r, va] += 1
    a.check(np.all(coverage == 1), name + ": exactoneOOFperrecordperrepeat")
    a.keep_hash(cache, project)
    state = read(folder / "greedy_state.json")
    path, candidates = state["path"], state["candidates"]
    if len(path) < 51:
        raise Pending(f"{name}: greedy completed {len(path)}/51 steps")
    a.check(len(path) == 51 and len(candidates) == 1326, name + ": fullgreedybudget")
    a.check(read(folder / "greedy_path.json") == path, name + ": greedy_pathmirror")
    a.check(read(folder / "greedy_candidates.json") == candidates, name + ": candidateledgermirror")
    previous = []
    for k, selected in enumerate(path, 1):
        rows = [r for r in candidates if r["k"] == k]
        expected = [f for f in features if f not in previous]
        a.check([r["added"] for r in rows] == expected, name + f": step{k} allremainingcandidatecoverage")
        a.check(len(rows) == 52-k, name + f": step{k} candidatecount")
        for row in rows:
            aa = np.asarray(row["fold_auc"])
            a.check(len(aa) == 5 and np.isfinite(aa).all(), name + f": step{k} validfoldauc")
            a.check(row["features"] == previous + [row["added"]], name + f": step{k} candidatefeatures")
            a.close(row["mean_auc"], aa.mean(), name + f": step{k} mean")
            a.close(row["sd_auc"], aa.std(ddof=1), name + f": step{k} SD")
            a.close(row["se_auc"], aa.std(ddof=1)/np.sqrt(5), name + f": step{k} SE")
        winner = max(rows, key=lambda r: float(np.mean(r["fold_auc"])))
        a.check(selected == winner, name + f": step{k} correctargmaxandtieorder")
        a.check(selected["k"] == k, name + f": step{k} consecutive")
        previous = selected["features"]
    peak = max(path, key=lambda r: float(np.mean(r["fold_auc"])))
    cutoff = float(np.mean(peak["fold_auc"]) - np.std(peak["fold_auc"], ddof=1)/np.sqrt(5))
    minimum = next(r for r in path if np.mean(r["fold_auc"]) >= cutoff - TOL)
    chosen = read(folder / "greedy_selection_locked.json")
    a.check(chosen["peak_k"] == peak["k"], name + ": peakK")
    a.close(chosen["one_se_cutoff"], cutoff, name + ": standardOneSEcutoff")
    a.check(chosen["one_se_k"] == minimum["k"] and chosen["one_se_features"] == minimum["features"], name + ": minimumeligibleKnotforcedold6")
    a.check(chosen["candidate_evaluations"] == 1326 and chosen["cv_fits"] == 6630, name + ": greedybudgetlock")
    a.keep_hash(folder / "greedy_state.json", project)
    tune = read(folder / "tune_protocol.json")
    a.check(tune["algorithm"] == "XGBoost" and tune["features"] == minimum["features"], name + ": tunedselectedfeatures")
    a.check(tune["n_candidates"] == 100 and tune["n_anchors"] == 8 and tune["n_sampler_proposals"] == 92, name + ": hundredcandidatebudget")
    a.check(tune["space"] == SPACE and tune["startup"] == 18 and tune["seed"] == seed, name + ": widesearchprotocol")
    a.check(tune["no_holdout_use"] and tune["no_pruning"] and tune["one_model_only"], name + ": tuneassumptions")
    a.check(tune["provenance"] == protocol["provenance"], name + ": sameselectionandtuneprovenance")
    trials = read(folder / "wide_trials.json")
    if len(trials) < 100:
        raise Pending(f"{name}: tuning completed {len(trials)}/100 candidates")
    a.check(len(trials) == 100 and [r["trial"] for r in trials] == list(range(100)), name + ": exact100orderedtrials")
    expected_npz = {f"trial_{i:03d}.npz" for i in range(100)}
    a.check({p.name for p in folder.glob("trial_*.npz")} == expected_npz, name + ": nooldextratrialfiles")
    anchors = independent_anchors(current["params"], grid["params"])
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=18), pruner=optuna.pruners.NopPruner()) if replay else None
    max_fold_difference = 0.
    for i, row in enumerate(trials):
        fpath = folder / row["predictions_file"]
        a.check(fpath.name == f"trial_{i:03d}.npz", name + f": trial{i} filename")
        with np.load(fpath) as saved:
            oo, q = saved["oof"], saved["mean_oof"]
            a.check(oo.shape == (3, len(d)) and q.shape == (len(d),), name + f": trial{i} OOFshape")
            a.check(np.isfinite(oo).all() and np.logical_and(oo >= 0, oo <= 1).all(), name + f": trial{i} validprobabilities")
            a.close(q, oo.mean(axis=0), name + f": trial{i} averagedOOF")
            aa = [roc_auc_score(d.y.to_numpy()[va], oo[r, va]) for r, j, tr, va in expected_folds]
            max_fold_difference = max(max_fold_difference, float(np.max(np.abs(np.asarray(aa) - np.asarray(row["fold_auc"])))))
            a.close(aa, row["fold_auc"], name + f": trial{i} all15foldAUCs")
            a.close(np.mean(aa), row["mean_cv_auc"], name + f": trial{i} mean15foldAUC")
            a.close(np.std(aa, ddof=1), row["fold_sd"], name + f": trial{i} foldSD")
            a.close(roc_auc_score(d.y, q), row["average_oof_auc"], name + f": trial{i} pooledaveragedOOFAUC")
        if i < 8:
            a.check(row["candidate"] == anchors[i][0] and row["params"] == canonical(anchors[i][1]), name + f": trial{i} exactanchor")
            if study is not None:
                study.add_trial(independent_anchor_trial(row))
        elif study is not None:
            trial = study.ask()
            a.check(independent_suggest(trial) == row["params"], name + f": trial{i} deterministicOptunareplay")
            study.tell(trial, row["mean_cv_auc"])
        a.keep_hash(fpath, project)
    best = max(trials, key=lambda r: float(np.mean(r["fold_auc"])))
    locked = read(folder / "locked_primary.json")
    a.check(locked["best_trial"] == best["trial"] and locked["params"] == best["params"], name + ": actualCVmaximumselected")
    a.check(locked["features"] == minimum["features"] and locked["n_features"] == minimum["k"], name + ": freshOneSEfeaturesinlock")
    a.check(locked["trials"] == 100 and locked["single_model_only"] and locked["model_seed"] == seed, name + ": finalspecification")
    a.close(locked["mean_15fold_auc"], best["mean_cv_auc"], name + ": finalCVmean")
    a.close(locked["average3_oof_auc"], best["average_oof_auc"], name + ": finalOOFAUC")
    with np.load(folder / best["predictions_file"]) as saved:
        q = saved["mean_oof"].copy()
    threshold = independent_youden(d.y, q)
    a.close(locked["threshold"], threshold, name + ": developmentonlyYouden")
    exported = pd.read_csv(folder / "development_oof.csv", float_precision="round_trip")
    a.check(exported.patient_id.tolist() == d.patient_id.tolist(), name + ": OOFstableIDorder")
    a.check(np.array_equal(exported.y, d.y) and exported.patient_key.tolist() == d.patient_key.tolist(), name + ": OOFlabelsandkeys")
    a.close(exported.probability, q, name + ": OOFexportequalsbesttrial")
    a.check(not set(exported.patient_id) & set(held.patient_id), name + ": noheldoutIDsintuningOOF")
    a.keep_hash(folder / "wide_trials.json", project)
    a.keep_hash(folder / "locked_primary.json", project)
    a.keep_hash(folder / "development_oof.csv", project)
    result = {"n_training_records": len(d), "greedy_steps": len(path), "greedy_candidates": len(candidates),
              "peak_k": peak["k"], "one_se_cutoff": cutoff, "minimum_eligible_k": minimum["k"],
              "selected_features": minimum["features"], "trials": len(trials), "best_cv_trial": best["trial"],
              "best_mean_15fold_auc": best["mean_cv_auc"], "best_average_oof_auc": best["average_oof_auc"],
              "max_recomputed_fold_auc_difference": max_fold_difference, "development_youden": threshold,
              "optuna_sampler_replay": "PASS_IF_NO_FAILURES" if replay else "NOT_RUN"}
    if name != "full":
        done = read(folder / "outer_complete.json")
        a.check(done["predictions_sha256"] == sha(folder / "outer_predictions.csv"), name + ": completedpredictionhash")
        a.check(done["metrics_sha256"] == sha(folder / "outer_metrics.json"), name + ": completedmetricshash")
        pred = pd.read_csv(folder / "outer_predictions.csv", float_precision="round_trip")
        met = read(folder / "outer_metrics.json")
        a.check(pred.patient_id.tolist() == held.patient_id.tolist(), name + ": outerheldoutIDorder")
        a.check(np.array_equal(pred.y, held.y), name + ": outerheldoutlabels")
        a.close(pred.threshold, threshold, name + ": outerlockedthreshold")
        a.check(np.array_equal(pred.prediction.astype(bool), pred.probability >= threshold), name + ": outerthresholdpredictions")
        a.close(met["roc_auc"], roc_auc_score(held.y, pred.probability), name + ": independentouterAUC")
        a.close(met["pr_auc"], average_precision_score(held.y, pred.probability), name + ": independentouterAP")
        a.check(met["features"] == locked["features"] and met["algorithm"] == "XGBoost", name + ": outerspecification")
        a.keep_hash(folder / "outer_predictions.csv", project)
        a.keep_hash(folder / "outer_metrics.json", project)
        result["outer_roc_auc"] = float(roc_auc_score(held.y, pred.probability))
    result["status"] = "PASS" if len(a.failures) == fail_before else "FAIL"
    a.contexts[name] = result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--context", choices=CONTEXTS + ["all"], default="all")
    parser.add_argument("--skip-sampler-replay", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    formal = project / "formal"
    a = Audit()
    try:
        source = formal / "input/cohort_observed.csv"
        x = pd.read_csv(source, dtype={"patient_id": str, "patient_key": str})
        a.check(len(x) == 1522 and x.patient_id.is_unique, "global:1522uniquerecords")
        a.check(x.groupby("group").size().to_dict() == {"B": 469, "F": 421, "J": 632}, "global:cohortgroups")
        a.check(x.groupby("split").size().to_dict() == {"development": 1072, "validation": 450}, "global:frozensizes")
        a.check(np.array_equal(x.y, (x.group == "B").astype(int)), "global:unchangedendpoint")
        frozen = pd.read_csv(formal / "input/frozen_split.csv").set_index("patient_id")
        a.check(set(frozen.index) == set(x.patient_id) and x.patient_id.map(frozen["split"]).eq(x.split).all(), "global:frozenassignments")
        d = x[x.split == "development"].sort_values("patient_id").reset_index(drop=True)
        v = x[x.split == "validation"].sort_values("patient_id").reset_index(drop=True)
        a.check(not set(d.patient_key) & set(v.patient_key), "global:holdoutkeyseparation")
        outer = pd.read_csv(formal / "input/frozen_outer_folds.csv").set_index("patient_id")
        a.check(set(outer.index) == set(d.patient_id), "global:outerIDcoverage")
        outer_id = d.patient_id.map(outer.outer_fold)
        inner = pd.read_csv(formal / "input/source_inner_fold_assignments.csv")
        repeated = pd.read_csv(formal / "input/source_repeat_fold_assignments.csv")
        cfg = yaml.safe_load((formal / "benchmark/original_config.yaml").read_text())
        labs = cfg["lab_features"]
        features = labs + ["NLR", "LMR", "PLR", "SII", "SIRI", "NMR", "age_num", "sex_male"]
        a.check(len(labs) == 43 and len(features) == len(set(features)) == 51, "global:43plus6plus2")
        for excluded in ["Control subgroup", "Clinical diagnosis", "ICD-10", "Clinical department", "Care setting", "patient_id", "patient_key", "y", "group", "split"]:
            a.check(excluded not in features, "global:excludes:" + excluded)
        status = read(formal / "analysis/benchmark/status.json")
        a.check(status["full_feature_contexts_complete"] == 60 and status["grid_evaluated"] == 1140 and status["optuna_finished"] == 5160, "global:benchmarkcompleted")
        ranking = pd.read_csv(formal / "analysis/benchmark/completed_nested_benchmark.csv").query('stage == "optuna"').sort_values("mean_outer_roc_auc", ascending=False, kind="stable")
        selected = read(formal / "analysis/selection/algorithm_selection.json")
        a.check(len(ranking) == 10 and ranking.iloc[0].algorithm == selected["winner"] == "XGBoost", "global:actualMeanAUCwinner")
        for name in CONTEXTS if args.context == "all" else [args.context]:
            if name == "full":
                train, held, seed = d, v, 11029
            else:
                i = int(name.rsplit("_", 1)[1])
                train = d[outer_id != i].reset_index(drop=True)
                held = d[outer_id == i].reset_index(drop=True)
                seed = 2029 + i*1000
            try:
                audit_context(a, project, train, held, name, seed, features, labs, inner, repeated, not args.skip_sampler_replay)
            except Pending as e:
                a.pending.append(str(e))
                a.contexts[name] = {"status": "INCOMPLETE", "reason": str(e)}
            except Exception as e:
                a.failures.append({"check": name + ": auditexception", "detail": str(e), "traceback": traceback.format_exc()})
                a.contexts[name] = {"status": "FAIL", "reason": str(e)}
        if args.context == "all" and not a.pending and all(a.contexts.get(c, {}).get("status") == "PASS" for c in CONTEXTS):
            folder = formal / "analysis/selection"
            combined = pd.read_csv(folder / "fixed_xgb_nested_oof.csv", float_precision="round_trip")
            summary = read(folder / "fixed_xgb_nested_summary.json")
            a.check(len(combined) == 1072 and combined.patient_id.is_unique and set(combined.patient_id) == set(d.patient_id), "global:nested1072OOFcoverage")
            a.check(not set(combined.patient_id) & set(v.patient_id), "global:nestedOOFexcludes450")
            a.check(combined.patient_id.map(outer.outer_fold).eq(combined.outer_fold).all(), "global:nestedOOFfrozenfolds")
            aa = [roc_auc_score(g.y, g.probability) for _, g in combined.groupby("outer_fold")]
            a.close(summary["mean_outer_auc"], np.mean(aa), "global:nestedMeanAUC")
            a.close(summary["sd_outer_auc"], np.std(aa, ddof=1), "global:nestedSDAUC")
            a.close(summary["pooled_oof_auc"], roc_auc_score(combined.y, combined.probability), "global:nestedPooledAUC")
            a.keep_hash(folder / "fixed_xgb_nested_oof.csv", project)
    except Pending as e:
        a.pending.append(str(e))
    except Exception as e:
        a.failures.append({"check": "global:auditexception", "detail": str(e), "traceback": traceback.format_exc()})
    result = {
        "status": "FAIL" if a.failures else "INCOMPLETE" if a.pending else "PASS",
        "scope": "Independent read-only saved-output audit; no model fitting or parameter search evaluation performed",
        "contexts_requested": args.context, "n_checks": a.checked, "failures": a.failures,
        "pending": a.pending, "contexts": a.contexts, "artifact_sha256": a.hashes,
        "limitations": [
            "Proves saved-output arithmetic/provenance; source audit establishes training-only preprocessing, not independent refit",
            "No required k; coincidence with prior six features is permitted if fresh greedy/OneSE supports it",
            "Global XGBoost family selected by benchmark; nested results conditional on that family",
            "Primary averaged development OOF is postselection; previously examined450 is not a fresh independent test",
            "Exploratory450-AUC-selected branch must remain separate and requires its own audit",
        ],
    }
    report = args.report or project / "qa" / ("audit_completed_selection.json" if args.context == "all" else f"audit_completed_selection_{args.context}.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "checks": a.checked, "failures": len(a.failures), "pending": len(a.pending), "report": str(report)}, ensure_ascii=False))
    raise SystemExit(1 if a.failures else 2 if a.pending else 0)

if __name__ == "__main__":
    main()
