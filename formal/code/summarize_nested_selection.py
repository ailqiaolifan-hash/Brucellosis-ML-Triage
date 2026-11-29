#!/usr/bin/env python3
"""Describe completed nested feature-selection stability; never select a new model."""
from pathlib import Path
import json
import itertools
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    selection = ROOT / 'analysis/selection'
    output = ROOT / 'analysis/final'
    config = yaml.safe_load((ROOT / 'input/original_config.yaml').read_text())
    features = list(config['lab_features']) + ['NLR', 'LMR', 'PLR', 'SII', 'SIRI', config['sixth_index'], 'age_num', 'sex_male']
    assert len(features) == len(set(features)) == 51
    full = json.loads((selection / 'full/locked_primary.json').read_text())
    sets = {}
    rows = []
    for index in range(1, 6):
        folder = selection / f'outer_{index}'
        assert (folder / 'outer_complete.json').exists(), f'Outer context {index} incomplete'
        lock = json.loads((folder / 'locked_primary.json').read_text())
        metrics = json.loads((folder / 'outer_metrics.json').read_text())
        sets[index] = set(lock['features'])
        assert len(sets[index]) == lock['n_features']
        assert metrics['features'] == lock['features']
        main = set(full['features'])
        rows.append({'outer_fold': index, 'n_outer_records': metrics['n'], 'n_cases': metrics['cases'],
                     'n_features': lock['n_features'], 'features_json': json.dumps(lock['features']),
                     'one_se_peak_k': lock['peak_k'], 'one_se_cutoff': lock['one_se_cutoff'],
                     'selected_trial': lock['best_trial'], 'mean_inner_15fold_auc': lock['mean_15fold_auc'],
                     'outer_auc': metrics['roc_auc'], 'threshold': metrics['threshold'],
                     'jaccard_with_full_development_selection': len(main & sets[index]) / len(main | sets[index]),
                     'scope': 'Descriptive stability across five overlapping outer-training partitions; XGBoost family fixed'})
    frequency = []
    for feature in features:
        included = [index for index in sets if feature in sets[index]]
        frequency.append({'feature': feature, 'selected_outer_contexts': len(included),
                          'total_outer_contexts': 5, 'selection_fraction': len(included) / 5,
                          'outer_contexts_json': json.dumps(included),
                          'selected_in_full_development_primary': feature in full['features'],
                          'full_development_greedy_position': full['features'].index(feature) + 1 if feature in full['features'] else None})
    paired = [{'outer_fold_1': a, 'outer_fold_2': b, 'shared_features': len(sets[a] & sets[b]),
               'union_features': len(sets[a] | sets[b]), 'jaccard': len(sets[a] & sets[b]) / len(sets[a] | sets[b])}
              for a, b in itertools.combinations(range(1, 6), 2)]
    pd.DataFrame(rows).to_csv(output / 'nested_feature_selection_contexts.csv', index=False, float_format='%.17g')
    pd.DataFrame(frequency).sort_values(['selected_outer_contexts', 'feature'], ascending=[False, True]).to_csv(
        output / 'nested_feature_selection_frequency.csv', index=False, float_format='%.17g')
    pd.DataFrame(paired).to_csv(output / 'nested_feature_selection_jaccard.csv', index=False, float_format='%.17g')
    print(json.dumps({'status': 'PASS', 'outer_contexts': 5, 'candidate_features': 51,
                      'primary_model_changed': False, 'feature_counts': [row['n_features'] for row in rows]}))


if __name__ == '__main__':
    main()
