#!/usr/bin/env python3
"""Describe already-computed DCA coordinates; never refit or select a model.

Every interval below describes consecutive points of the supplied threshold grid.
It is not an interpolation or simultaneous-confidence claim.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=Path, default=Path(__file__).resolve().parents[1] / 'analysis/final')
    args = ap.parse_args()
    frame = pd.read_csv(args.results / 'dca_coordinates.csv', float_precision='round_trip')
    required = ['scenario', 'target_prevalence', 'threshold', 'model', 'lower',
                'test_all', 'test_none', 'delta_vs_test_all_lo', 'bootstrap_valid']
    if not set(required).issubset(frame.columns):
        raise ValueError('Missing DCA source fields')
    if frame.duplicated(['scenario', 'target_prevalence', 'threshold']).any():
        raise ValueError('Duplicate DCA grid coordinates')
    frame = frame.sort_values(['scenario', 'target_prevalence', 'threshold']).reset_index(drop=True)
    frame['delta_vs_test_none'] = frame['model'] - frame['test_none']
    frame['point_estimate_exceeds_both'] = (frame['model'] > frame['test_all']) & (frame['model'] > frame['test_none'])
    frame['pointwise_lower_bound_exceeds_both'] = (frame['lower'] > frame['test_none']) & (frame['delta_vs_test_all_lo'] > 0)
    frame['interpretation'] = 'Evaluated grid points only; pointwise conditional intervals; no interpolation or simultaneous band'
    frame.to_csv(args.results / 'dca_benefit_threshold_grid.csv', index=False, float_format='%.17g')
    ranges = []
    summaries = []
    for (scenario, prevalence), group in frame.groupby(['scenario', 'target_prevalence'], sort=False):
        group = group.reset_index(drop=True)
        for flag in ['point_estimate_exceeds_both', 'pointwise_lower_bound_exceeds_both']:
            values = group[flag].to_numpy(dtype=bool)
            summaries.append({'scenario': scenario, 'target_prevalence': prevalence, 'criterion': flag,
                              'n_grid_points': len(group), 'n_qualifying_points': int(values.sum()),
                              'threshold_grid_min': group.threshold.min(), 'threshold_grid_max': group.threshold.max(),
                              'interval_scope': 'discrete grid; conditional fixed-model bootstrap; not simultaneous'})
            start = None
            for index in range(len(group) + 1):
                active = index < len(group) and bool(values[index])
                if active and start is None:
                    start = index
                elif not active and start is not None:
                    subset = group.iloc[start:index]
                    ranges.append({'scenario': scenario, 'target_prevalence': prevalence, 'criterion': flag,
                                   'first_evaluated_threshold': float(subset.threshold.iloc[0]),
                                   'last_evaluated_threshold': float(subset.threshold.iloc[-1]),
                                   'n_consecutive_evaluated_points': len(subset),
                                   'evaluated_thresholds_json': json.dumps(subset.threshold.tolist()),
                                   'interpretation': 'Consecutive evaluated points, not a proven continuous interval'})
                    start = None
    pd.DataFrame(summaries).to_csv(args.results / 'dca_benefit_summary.csv', index=False, float_format='%.17g')
    pd.DataFrame(ranges).to_csv(args.results / 'dca_benefit_grid_ranges.csv', index=False, float_format='%.17g')
    assert np.allclose(frame.delta_vs_test_all, frame.model - frame.test_all, rtol=0, atol=1e-14)
    print(json.dumps({'status': 'PASS', 'grid_rows': len(frame), 'scenarios': len(summaries) // 2,
                      'source': str(args.results / 'dca_coordinates.csv')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
