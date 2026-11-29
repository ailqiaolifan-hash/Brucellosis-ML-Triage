"""Verify supplementary figure coordinates without fitting or plotting models."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score


def verify(inputs: Path):
    def read(name):
        return pd.read_csv(inputs / name, float_precision="round_trip")

    def near(actual, expected, name):
        assert np.allclose(actual, expected, rtol=0, atol=1e-10, equal_nan=True), name

    primary = read("primary_metrics.csv").query('split == "validation"').iloc[0]
    test = read("test_predictions.csv").set_index("patient_id", drop=False)
    features = read("locked_features.csv").feature.tolist()
    result = {}

    def pred_metrics(pred, m):
        assert pred.patient_id.is_unique and len(pred) == int(m["n"])
        assert set(pred.patient_id) <= set(test.index)
        paired = test.loc[pred.patient_id]
        near(pred.y.to_numpy(), paired.y.to_numpy(), "prediction labels")
        y = pred.y.to_numpy(dtype=int)
        p = pred.probability.to_numpy(dtype=float)
        assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
        near(roc_auc_score(y, p), m["roc_auc"], "ROC-AUC")
        near(average_precision_score(y, p), m["pr_auc"], "AP")
        q = p >= m["threshold"]
        counts = {"tp": int(np.sum(q & (y == 1))),
                  "tn": int(np.sum(~q & (y == 0))),
                  "fp": int(np.sum(q & (y == 0))),
                  "fn": int(np.sum(~q & (y == 1)))}
        for k, v in counts.items():
            near(v, m[k], k)
        near(counts["tp"] / np.sum(y == 1), m["sensitivity"], "sensitivity")
        near(counts["tn"] / np.sum(y == 0), m["specificity"], "specificity")

    miss = read("missingness_before_imputation.csv")
    miss = miss[(miss.split == "all") & miss.group.isin(["B", "F", "J"])]
    assert len(miss) == 153 and miss.feature.nunique() == 51
    assert not miss.duplicated(["group", "feature"]).any()
    near(miss.missing / miss.n, miss.missing_fraction, "missingness fractions")
    assert miss.missing_fraction.between(0, 1).all()
    for group, n in {"B": 469, "F": 421, "J": 632}.items():
        assert (miss.loc[miss.group == group, "n"] == n).all()
    result["FigureS1_missingness"] = {"passed": True, "variables": 51,
                                     "cells": 153, "missing_cells_all51": int(miss.missing.sum())}

    bm = read("baseline_metrics.csv")
    bp = read("baseline_validation_predictions.csv")
    display = ["age_sex", "selected_lab_only", "selected_no_sex", "selected_no_age",
               "all51", "all_labs_no_demographics"]
    assert set(display) <= set(bm.model)
    for model in display:
        m = bm[bm.model == model]
        assert len(m) == 1
        pred = bp[bp.model == model]
        assert len(pred) == 450 and set(pred.patient_id) == set(test.index)
        pred_metrics(pred, m.iloc[0])
    result["FigureS2_baselines"] = {"passed": True, "reference_plus_comparators": 7,
                                    "identical_validation_records_per_series": 450}

    sg = read("subgroup_metrics.csv")
    masks = {
        "B_vs_F": test.group.isin(["B", "F"]),
        "B_vs_J": test.group.isin(["B", "J"]),
        "female": test.sex_male == 0,
        "male": test.sex_male == 1,
        "18-39": (test.age_num >= 18) & (test.age_num < 40),
        "40-59": (test.age_num >= 40) & (test.age_num < 60),
        "60-74": (test.age_num >= 60) & (test.age_num < 75),
        "75+": test.age_num >= 75,
    }
    assert len(sg) == len(masks) and set(sg.group) == set(masks)
    for _, row in sg.iterrows():
        near(row.threshold, primary.threshold, "subgroup frozen threshold")
        pred_metrics(test[masks[row.group]], row)
    sparse = sg[(sg.cases < 5) | (sg.controls < 5)]
    result["FigureS3_subgroups"] = {"passed": True, "groups": 8,
        "sparse_group_display_rule": "Suppress AUC/AP CI if either class<5; sensitivity CI if cases<5; specificity CI if controls<5; retain points.",
        "sparse_groups": sparse[["group", "n", "cases", "controls"]].to_dict("records")}

    ps = read("prevalence_scenarios.csv")
    near(ps.prevalence, [.01, .02, .05, .1, .2], "prevalence grid")
    se, sp, pi = primary.sensitivity, primary.specificity, ps.prevalence
    near(ps.ppv, se * pi / (se * pi + (1-sp) * (1-pi)), "prevalence PPV")
    near(ps.npv, sp * (1-pi) / ((1-se) * pi + sp * (1-pi)), "prevalence NPV")
    result["FigureS4_prevalence"] = {"passed": True, "assumed_prevalences": pi.tolist(),
                                    "threshold_frozen": float(primary.threshold)}

    dca = read("dca_coordinates.csv")
    dca = dca[(dca.scenario == "assumed_target_prevalence_prior_shift") &
              (dca.threshold >= .01-1e-9) & (dca.threshold <= .05+1e-9)]
    assert dca.target_prevalence.nunique() == 5 and len(dca) > 0
    p = test.probability.to_numpy()
    y = test.y.to_numpy()
    for _, row in dca.iterrows():
        prior = row.target_prevalence
        q = expit(logit(np.clip(p, 1e-9, 1-1e-9)) + logit(prior) - logit(row.source_prevalence))
        positive = q >= row.threshold
        expected = prior * np.mean(positive[y == 1]) - (1-prior) * np.mean(positive[y == 0]) * row.threshold/(1-row.threshold)
        near(expected, row.model, "target DCA net benefit")
        near(prior - (1-prior)*row.threshold/(1-row.threshold), row.test_all, "target DCA all")
        assert row.lower <= row.upper and row.bootstrap_valid == 1000
    result["FigureS5_target_dca_low_thresholds"] = {"passed": True, "prevalence_panels": 5,
                                                   "coordinates_checked": len(dca)}

    cm = read("complete_case_metrics.csv")
    cp = read("complete_case_predictions.csv")
    assert set(cm.model) == {"same_locked_model_complete_subset", "complete_case_retrain"}
    subsets = []
    for _, row in cm.iterrows():
        pred = cp[cp.model == row.model]
        pred_metrics(pred, row)
        subsets.append(set(pred.patient_id))
        if row.model == "same_locked_model_complete_subset":
            near(pred.probability.to_numpy(), test.loc[pred.patient_id, "probability"].to_numpy(),
                 "complete-case locked primary probabilities")
            near(row.threshold, primary.threshold, "locked complete-case threshold")
    assert subsets[0] == subsets[1]
    result["FigureS6_complete_cases"] = {"passed": True, "analyses": len(cm),
                                         "same_complete_validation_records": len(subsets[0])}

    cq = read("feature_correlations_spearman.csv").set_index("feature")
    values = read("validation_shap_long.csv").pivot(index="patient_id", columns="feature", values="feature_value")
    corr = values[features].corr(method="spearman")
    near(cq.loc[features, features], corr.loc[features, features], "Spearman correlation")
    result["FigureS7_correlation"] = {"passed": True, "dimensions": [len(features), len(features)],
                                     "source": "exact validation model inputs in original feature units"}

    ab = read("ablation_paired_auc.csv")
    am = read("ablation_metrics.csv")
    ap = read("ablation_validation_predictions.csv")
    assert len(ab) == len(features) and set(ab.feature) == set(features)
    assert set(ab.display_difference_direction) == {"primary_minus_ablated_on_identical_records"}
    for _, row in ab.iterrows():
        m = am[am.removed == row.feature]
        assert len(m) == 1
        m = m.iloc[0]
        pred = ap[ap.removed == row.feature]
        assert set(pred.patient_id) == set(test.index)
        pred_metrics(pred, m)
        near(primary.roc_auc - m.roc_auc, row.auc_difference, "ablation display direction")
    if "source_auc_difference" in ab:
        near(ab.auc_difference, -ab.source_auc_difference, "ablation point sign flip")
        near(ab.ci_lower, -ab.source_ci_upper, "ablation lower bound sign flip")
        near(ab.ci_upper, -ab.source_ci_lower, "ablation upper bound sign flip")
    assert (ab.ci_lower <= ab.ci_upper).all()
    result["FigureS8_ablation"] = {"passed": True, "ablations": len(ab),
                                   "source_direction": "ablated minus primary",
                                   "display_direction": "primary minus ablated; CI endpoints swapped and negated"}
    return result
