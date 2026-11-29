#!/usr/bin/env python3
"""Independent saved-output audit of conditional nested OOF and its intervals.

No estimator construction, fitting, tuning, or mutation of analysis outputs.
"""
from pathlib import Path
import json
import itertools
import traceback
import numpy as np
import pandas as pd
import yaml
from audit_completed_exploratory import metrics, draws, youden, sha, read, KEYS

PROJECT = Path(__file__).resolve().parent.parent
FORMAL = PROJECT / 'formal'
SEL = FORMAL / 'analysis/selection'
OUT = FORMAL / 'analysis/final'


def main():
    checks = []
    report = {}
    hashes = {}

    def ck(ok, name):
        checks.append({'check': name, 'passed': bool(ok)})

    def close(a, b, name, tol=1e-12):
        ck(np.allclose(a, b, atol=tol, rtol=0, equal_nan=True), name)

    try:
        data = pd.read_csv(FORMAL / 'input/cohort_observed.csv')
        d = data.query('split == "development"').sort_values('patient_id').reset_index(drop=True)
        v = data.query('split == "validation"')
        frozen = pd.read_csv(FORMAL / 'input/frozen_outer_folds.csv').set_index('patient_id').loc[d.patient_id]
        full = read(SEL / 'full/locked_primary.json')
        protected = [SEL / 'full/locked_primary.json', OUT / 'locked_model.joblib', OUT / 'row_level_predictions.csv']
        before = {str(p.relative_to(PROJECT)): sha(p) for p in protected}
        p = pd.read_csv(OUT / 'conditional_nested_predictions.csv', float_precision='round_trip')
        source = pd.read_csv(SEL / 'fixed_xgb_nested_oof.csv', float_precision='round_trip').set_index('patient_id').loc[d.patient_id].reset_index()
        ck(len(d) == len(p) == 1072 and p.patient_id.is_unique, 'exactly1072unique development OOF records')
        ck(p.patient_id.tolist() == d.patient_id.tolist(), 'development stable row ordering')
        ck(not set(p.patient_id) & set(v.patient_id), 'no450 validation records in nested OOF')
        for col in source:
            ck(col in p and np.array_equal(p[col].to_numpy(), source[col].to_numpy()), 'source unchanged ' + col)
        ck(np.array_equal(p.outer_fold, frozen.outer_fold), 'eachrow frozen outer assignment')
        ck(np.array_equal(p.y, d.y) and np.array_equal(p.patient_key, d.patient_key), 'labels and frozen linkage keys align')
        ck(np.isfinite(p.probability).all() and p.probability.between(0, 1).all(), 'finite probabilities in range')
        ck(np.array_equal(p.prediction, p.probability >= p.threshold), 'eachrecord uses own threshold')
        sets = {}
        contexts = pd.read_csv(OUT / 'nested_feature_selection_contexts.csv', float_precision='round_trip')
        ck(contexts.outer_fold.tolist() == list(range(1, 6)), 'five stability contexts complete')
        for outer in range(1, 6):
            folder = SEL / f'outer_{outer}'
            lock = read(folder / 'locked_primary.json')
            metric = read(folder / 'outer_metrics.json')
            rows = p[p.outer_fold == outer]
            ck(lock['algorithm'] == metric['algorithm'] == 'XGBoost', f'outer{outer} fixed family')
            ck(np.array_equal(rows.threshold, np.full(len(rows), lock['threshold'])), f'outer{outer} eachrow locked threshold')
            close(lock['threshold'], metric['threshold'], f'outer{outer} metric threshold')
            inner_d = d[frozen.outer_fold.to_numpy() != outer].reset_index(drop=True)
            trials = read(folder / 'wide_trials.json')
            selected = next(t for t in trials if t['trial'] == lock['best_trial'])
            with np.load(folder / selected['predictions_file']) as a:
                q = a['mean_oof'].copy()
            ck(len(q) == len(inner_d), f'outer{outer} threshold source onlyoutertraining')
            close(youden(inner_d.y, q), lock['threshold'], f'outer{outer} independently recomputed trainingOOF Youden')
            point = metrics(rows.y, rows.probability, rows.threshold.to_numpy())
            for name, value in point.items():
                close(metric[name], value, f'outer{outer} heldout metric ' + name)
            sets[outer] = set(lock['features'])
            cr = contexts[contexts.outer_fold == outer].iloc[0]
            ck(json.loads(cr.features_json) == lock['features'], f'outer{outer} stability feature list')
            for col, value in [('n_outer_records', len(rows)), ('n_cases', int(rows.y.sum())),
                               ('n_features', len(sets[outer])), ('one_se_peak_k', lock['peak_k']),
                               ('one_se_cutoff', lock['one_se_cutoff']), ('selected_trial', lock['best_trial']),
                               ('mean_inner_15fold_auc', lock['mean_15fold_auc']), ('outer_auc', point['roc_auc']),
                               ('threshold', lock['threshold'])]:
                close(cr[col], value, f'outer{outer} stability ' + col)
            fs = set(full['features'])
            close(cr.jaccard_with_full_development_selection, len(fs & sets[outer]) / len(fs | sets[outer]), f'outer{outer} fullprimary Jaccard')
            ck('Descriptive' in cr.scope and 'XGBoost family fixed' in cr.scope, f'outer{outer} scope label')

        ck(p.threshold.nunique() == 5, 'five retained outertraining-specific thresholds')
        bt = pd.read_csv(OUT / 'bootstrap_conditional_nested_oof.csv', float_precision='round_trip')
        ck(len(bt) == 1000 and bt.replicate.tolist() == list(range(1, 1001)), 'exact1000 bootstrap replicates')
        y = p.y.to_numpy()
        prob = p.probability.to_numpy()
        thresholds = p.threshold.to_numpy()
        calculated = pd.DataFrame([metrics(y[ix], prob[ix], thresholds[ix]) for ix in draws(d.patient_key)])
        for col in calculated:
            close(bt[col], calculated[col], 'all1000 bootstrap ' + col)
        table = pd.read_csv(OUT / 'conditional_nested_metrics.csv', float_precision='round_trip')
        ck(len(table) == 1, 'one conditionalnested summary')
        summary = table.iloc[0]
        point = metrics(y, prob, thresholds)
        for col, value in point.items():
            close(summary[col], value, 'pooled metric ' + col)
        for col in KEYS:
            x = calculated[col].dropna()
            close([summary[col + '_lo'], summary[col + '_hi']], x.quantile([.025, .975]), 'percentile CI ' + col)
            ck(summary[col + '_bootstrap_valid'] == len(x), 'validbootstrap ' + col)
        ck(summary['split'] == 'conditional_fixed_XGBoost_nested_oof', 'conditionalfamily splitname')
        ck(summary['threshold_rule'] == 'outer-training-specific OOF Youden', 'thresholdrule metadata')
        ck('algorithmfamily selection conditional' in summary['scope'], 'familyselection limitation explicit')
        ck(summary['bootstrap_unit'] == 'frozen_linkage_key_cluster', 'cluster bootstrap unit')

        config = yaml.safe_load((FORMAL / 'input/original_config.yaml').read_text())
        features = config['lab_features'] + ['NLR', 'LMR', 'PLR', 'SII', 'SIRI', config['sixth_index'], 'age_num', 'sex_male']
        freq = pd.read_csv(OUT / 'nested_feature_selection_frequency.csv', float_precision='round_trip')
        ck(len(freq) == len(features) == len(set(features)) == 51 and set(freq.feature) == set(features), 'frequency exact51 features')
        for feature in features:
            fr = freq[freq.feature == feature].iloc[0]
            included = [n for n in sets if feature in sets[n]]
            ck(fr.selected_outer_contexts == len(included) and fr.total_outer_contexts == 5, 'frequency count ' + feature)
            close(fr.selection_fraction, len(included) / 5, 'frequency fraction ' + feature)
            ck(json.loads(fr.outer_contexts_json) == included, 'frequency contextlist ' + feature)
            ck(bool(fr.selected_in_full_development_primary) == (feature in full['features']), 'frequency primary flag ' + feature)
            if feature in full['features']:
                ck(fr.full_development_greedy_position == full['features'].index(feature) + 1, 'frequency primary position ' + feature)
            else:
                ck(pd.isna(fr.full_development_greedy_position), 'frequency no primary position ' + feature)
        jac = pd.read_csv(OUT / 'nested_feature_selection_jaccard.csv', float_precision='round_trip')
        ck(len(jac) == 10 and not jac[['outer_fold_1', 'outer_fold_2']].duplicated().any(), 'ten pairwise Jaccards')
        for a, b in itertools.combinations(range(1, 6), 2):
            jr = jac[(jac.outer_fold_1 == a) & (jac.outer_fold_2 == b)].iloc[0]
            shared = len(sets[a] & sets[b])
            union = len(sets[a] | sets[b])
            ck(jr.shared_features == shared and jr.union_features == union, f'Jaccard{a}-{b} sizes')
            close(jr.jaccard, shared / union, f'Jaccard{a}-{b} value')
        after = {str(p.relative_to(PROJECT)): sha(p) for p in protected}
        ck(before == after, 'primary lock model andpredictions unchanged')
        for name in ['conditional_nested_predictions.csv', 'conditional_nested_metrics.csv', 'bootstrap_conditional_nested_oof.csv',
                     'nested_feature_selection_contexts.csv', 'nested_feature_selection_frequency.csv', 'nested_feature_selection_jaccard.csv']:
            hashes[name] = sha(OUT / name)
        report.update(n_records=len(p), cases=int(p.y.sum()), controls=int((p.y == 0).sum()),
                      bootstrap_replicates_recomputed=len(calculated), outer_feature_counts=[len(sets[i]) for i in range(1, 6)],
                      outer_thresholds=[read(SEL / f'outer_{i}/locked_primary.json')['threshold'] for i in range(1, 6)],
                      pooled_auc=point['roc_auc'], auc_ci=calculated.roc_auc.quantile([.025, .975]).tolist(),
                      outer_mean_auc=float(contexts.outer_auc.mean()), outer_sd_auc=float(contexts.outer_auc.std(ddof=1)),
                      point_metrics=point, primary_protected_sha256=after)
    except Exception as e:
        checks.append({'check': 'audit exception', 'passed': False, 'error': str(e), 'traceback': traceback.format_exc()})
    failed = [c for c in checks if not c['passed']]
    report.update(status='PASS' if not failed else 'FAIL', n_checks=len(checks), failures=failed,
                  scope='Independent saved-output numerical audit; no fitting; each row keeps its own outer-training threshold',
                  artifact_sha256=hashes,
                  limitations=['XGBoost family was chosen globally; nested assessment conditions on this family.',
                               'Bootstrap resamples stored OOF predictions, not the entire model-development algorithm.',
                               'Frozen linkage keys are not asserted to be verified unique-person identities.',
                               'Feature frequencies are descriptive across five overlapping outer-training partitions.'])
    target = PROJECT / 'qa/audit_completed_nested_summary.json'
    target.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({k: report.get(k) for k in ['status', 'n_checks', 'n_records', 'bootstrap_replicates_recomputed',
                                               'outer_feature_counts', 'pooled_auc', 'auc_ci', 'outer_mean_auc', 'outer_sd_auc']}))
    if failed:
        print(json.dumps(failed, indent=2, ensure_ascii=False))
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__':
    main()
