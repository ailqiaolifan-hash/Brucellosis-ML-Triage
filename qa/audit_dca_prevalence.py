#!/usr/bin/env python3
"""Independent fixed-prediction DCA / prevalence audit; no model imports or fit."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args()
    project = args.project.resolve()
    final = project / 'formal/analysis/final'
    saved = pd.read_csv(final / 'row_level_predictions.csv', float_precision='round_trip')
    validation = saved[saved.split == 'validation'].reset_index(drop=True)
    development = saved[saved.split == 'development_oof']
    y = validation.y.to_numpy(dtype=int)
    probability = validation.probability.to_numpy(dtype=float)
    threshold = float(validation.threshold.iloc[0])
    keys = validation.patient_key.to_numpy()
    unique = np.unique(keys)
    members = [np.where(keys == value)[0] for value in unique]
    rng = np.random.default_rng(2029)
    draws = [np.concatenate([members[int(index)] for index in rng.integers(0, len(unique), size=len(unique))]) for _ in range(1000)]
    points = pd.read_csv(final / 'dca_coordinates.csv', float_precision='round_trip')
    checks = []
    payload = {}
    def same(name, actual, expected, tol=1e-12):
        actual = np.asarray(actual, dtype=float)
        expected = np.asarray(expected, dtype=float)
        delta = float(np.nanmax(np.abs(actual - expected))) if actual.size else 0.
        checks.append({'check': name, 'passed': bool(np.allclose(actual, expected, atol=tol, rtol=0, equal_nan=True)), 'max_abs_error': delta})
    for number, ((scenario, prevalence), rows) in enumerate(points.groupby(['scenario', 'target_prevalence'], sort=False)):
        rows = rows.sort_values('threshold')
        cuts = rows.threshold.to_numpy()
        odds = cuts / (1 - cuts)
        source = float(development.y.mean())
        same(f'{number}_source_prevalence', rows.source_development_prevalence, source)
        adjusted = scenario == 'assumed_prevalence'
        q = expit(logit(np.clip(probability, 1e-9, 1 - 1e-9)) + logit(prevalence) - logit(source)) if adjusted else probability
        calls = q[:, None] >= cuts[None, :]
        point = prevalence * calls[y == 1].mean(axis=0) - (1 - prevalence) * calls[y == 0].mean(axis=0) * odds
        all_point = prevalence - (1 - prevalence) * odds
        net, all_net = [], []
        for take in draws:
            outcome, decisions = y[take], calls[take]
            if np.unique(outcome).size < 2:
                continue
            fraction = prevalence if adjusted else outcome.mean()
            net.append(fraction * decisions[outcome == 1].mean(axis=0) - (1 - fraction) * decisions[outcome == 0].mean(axis=0) * odds)
            all_net.append(fraction - (1 - fraction) * odds)
        net, all_net = np.asarray(net), np.asarray(all_net)
        lo, hi = np.quantile(net, [0.025, 0.975], axis=0)
        delta_lo, delta_hi = np.quantile(net - all_net, [0.025, 0.975], axis=0)
        for field, value in {'model': point, 'lower': lo, 'upper': hi, 'test_all': all_point, 'test_none': 0.,
                             'delta_vs_test_all': point - all_point, 'delta_vs_test_all_lo': delta_lo,
                             'delta_vs_test_all_hi': delta_hi, 'bootstrap_valid': len(net)}.items():
            same(f'{number}_{scenario}_{prevalence}_{field}', value, rows[field])
        payload[f'scenario_{number}_threshold'] = cuts
        payload[f'scenario_{number}_net_benefit'] = net
        payload[f'scenario_{number}_test_all'] = all_net
        payload[f'scenario_{number}_label'] = np.asarray([scenario, str(prevalence)])
    # Independent Bayes calculation at the fixed classifier threshold.
    se = (probability[y == 1] >= threshold).mean()
    sp = (probability[y == 0] < threshold).mean()
    bootstrap_se, bootstrap_sp = [], []
    for take in draws:
        yy, pp = y[take], probability[take]
        bootstrap_se.append((pp[yy == 1] >= threshold).mean())
        bootstrap_sp.append((pp[yy == 0] < threshold).mean())
    bootstrap_se, bootstrap_sp = np.asarray(bootstrap_se), np.asarray(bootstrap_sp)
    scenarios = pd.read_csv(final / 'prevalence_scenarios.csv', float_precision='round_trip')
    for row in scenarios.to_dict('records'):
        prevalence = row['prevalence']
        tp, fp = prevalence * se, (1 - prevalence) * (1 - sp)
        tn, fn = (1 - prevalence) * sp, prevalence * (1 - se)
        ppv, npv = tp / (tp + fp), tn / (tn + fn)
        bt_ppv = prevalence * bootstrap_se / (prevalence * bootstrap_se + (1 - prevalence) * (1 - bootstrap_sp))
        bt_npv = (1 - prevalence) * bootstrap_sp / ((1 - prevalence) * bootstrap_sp + prevalence * (1 - bootstrap_se))
        ppv_lo, ppv_hi = np.quantile(bt_ppv, [0.025, 0.975])
        npv_lo, npv_hi = np.quantile(bt_npv, [0.025, 0.975])
        for field, value in {'threshold': threshold, 'sensitivity': se, 'specificity': sp, 'ppv': ppv, 'npv': npv,
                             'missed_per_1000': 1000 * fn, 'tests_per_1000': 1000 * (tp + fp),
                             'tests_avoided_per_1000': 1000 * (tn + fn), 'ppv_lo': ppv_lo, 'ppv_hi': ppv_hi,
                             'npv_lo': npv_lo, 'npv_hi': npv_hi}.items():
            same(f'prevalence_{prevalence}_{field}', value, row[field])
    ok = all(row['passed'] for row in checks)
    audit = {'status': 'PASS' if ok else 'FAIL', 'checks': len(checks), 'failures': [row for row in checks if not row['passed']],
             'DCA_scenarios': 6, 'DCA_grid_rows': len(points), 'bootstrap_draws': len(draws),
             'bootstrap_unit': 'frozen anonymous linkage-key clusters', 'no_fitting_or_parameter_selection': True,
             'interpretation': 'fixed-prediction pointwise conditional intervals; no selection correction or simultaneous coverage',
             'source_hashes': {name: hashlib.sha256((final / name).read_bytes()).hexdigest()
                              for name in ['row_level_predictions.csv', 'dca_coordinates.csv', 'prevalence_scenarios.csv']}}
    pd.DataFrame(checks).to_csv(project / 'qa/dca_prevalence_checks.csv', index=False)
    (project / 'qa/audit_dca_prevalence.json').write_text(json.dumps(audit, indent=2) + '\n')
    if not ok:
        print(json.dumps(audit, indent=2))
        raise SystemExit(1)
    np.savez_compressed(project / 'qa/recomputed_dca_bootstrap_replicates.npz', **payload)
    print(json.dumps(audit))


if __name__ == '__main__':
    main()
