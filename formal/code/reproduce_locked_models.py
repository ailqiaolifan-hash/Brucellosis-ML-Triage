#!/usr/bin/env python3
"""Verify saved single-model predictions, optionally refit locked specifications.

Uses the frozen 1,072/450 split. It never searches parameters, changes features,
reuses validation donors, or rewrites any primary result.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

FORMAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FORMAL / 'benchmark'))
from core import Prep, prob
from search_models import fit
import round2_stageB as bench
from predict import branch_paths, predict_frame


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--refit', action='store_true')
    ap.add_argument('--branch', choices=['primary', 'exploratory', 'both'], default='both')
    ap.add_argument('--out', type=Path, default=FORMAL.parent / 'qa/locked_model_replay.json')
    args = ap.parse_args()
    development, validation, _ = bench.load(FORMAL / 'input/cohort_observed.csv')
    rows = []
    for branch in (['primary', 'exploratory'] if args.branch == 'both' else [args.branch]):
        model_path, spec_path = branch_paths(branch)
        artifact = joblib.load(model_path)
        spec = json.loads(spec_path.read_text())
        assert artifact['features'] == spec['features']
        assert artifact['threshold'] == spec['threshold']
        pred_path = (FORMAL / 'analysis/final/row_level_predictions.csv' if branch == 'primary'
                     else FORMAL / 'analysis/exploratory_validation_selected/selected_row_level_predictions.csv')
        reference = pd.read_csv(pred_path, float_precision='round_trip')
        reference = reference[reference.patient_id.isin(validation.patient_id)].set_index('patient_id').loc[validation.patient_id]
        assert len(reference) == 450 and reference.index.is_unique
        assert np.array_equal(reference.y.to_numpy(), validation.y.to_numpy())
        expected = reference.probability.to_numpy()
        saved = predict_frame(validation, artifact).probability_brucellosis.to_numpy()
        assert np.array_equal(saved, expected), f'{branch} saved-model predictions differ'
        summary = {'branch': branch, 'status': 'PASS', 'records': 450,
                   'saved_predictions_bitwise_equal': True,
                   'roc_auc': float(roc_auc_score(validation.y, saved)),
                   'threshold': artifact['threshold'], 'refit_performed': args.refit,
                   'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest()}
        if args.refit:
            processor = Prep(bench.CFG).fit(development)
            estimator, warnings = fit('XGBoost', spec['params'], processor.transform(development)[spec['features']],
                                      development.y, spec['model_seed'])
            fresh = prob(estimator, processor.transform(validation)[spec['features']])
            assert np.array_equal(fresh, expected), f'{branch} refitted-model predictions differ'
            summary.update(refit_predictions_bitwise_equal=True, convergence_warnings=warnings)
        rows.append(summary)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'status': 'PASS', 'results': rows}, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(rows, ensure_ascii=False))


if __name__ == '__main__':
    main()
