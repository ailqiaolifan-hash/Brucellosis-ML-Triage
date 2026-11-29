#!/usr/bin/env python3
"""Forward predictions with an archived SINGLE model, without fitting.

Input is canonical, observed/unfilled numeric data in the original laboratory
units. Both stored branches use the 43-laboratory KNN donor panel, age_num and
sex_male. Extra columns, outcomes and clinical metadata are never model inputs.
Forward predictions for development records are NOT OOF predictions.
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

FORMAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FORMAL / 'benchmark'))
from core import prob  # Also makes the archived core.Prep class available.


def branch_paths(branch):
    if branch == 'primary':
        return (FORMAL / 'analysis/final/locked_model.joblib',
                FORMAL / 'analysis/final/locked_primary.json')
    return (FORMAL / 'analysis/exploratory_validation_selected/selected_single_model.joblib',
            FORMAL / 'analysis/exploratory_validation_selected/selected_parameters_and_threshold.json')


def predict_frame(frame, bundle):
    preprocessor = bundle['preprocessor']
    required = list(preprocessor.labs) + ['age_num', 'sex_male']
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f'Missing canonical input columns: {missing}')
    inputs = frame.loc[:, required].apply(pd.to_numeric, errors='raise')
    if np.isinf(inputs.to_numpy()).any():
        raise ValueError('Input contains an infinite value')
    if inputs[['age_num', 'sex_male']].isna().any().any():
        raise ValueError('Age and sex must be observed')
    if (inputs.age_num < 18).any() or not inputs.sex_male.isin([0, 1]).all():
        raise ValueError('The frozen adult model requires age >=18 and sex_male encoded as 0/1')
    transformed = preprocessor.transform(inputs)
    scores = prob(bundle['model'], transformed[bundle['features']])
    threshold = float(bundle['threshold'])
    identity_fields = [field for field in ['patient_id', 'record_id', 'candidate_No', 'source_sheet', 'source_row'] if field in frame]
    result = frame[identity_fields].copy()
    result['probability_brucellosis'] = scores
    result['threshold'] = threshold
    result['prediction_brucellosis'] = (scores >= threshold).astype(int)
    result['raw_laboratory_values_missing'] = inputs[preprocessor.labs].isna().sum(axis=1)
    result['prediction_origin'] = 'single_model_forward_prediction_not_development_OOF'
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--branch', choices=['primary', 'exploratory'], default='primary')
    ap.add_argument('--subset', choices=['all', 'development', 'validation'], default='all')
    args = ap.parse_args()
    model_path, spec_path = branch_paths(args.branch)
    bundle = joblib.load(model_path)
    spec = json.loads(spec_path.read_text())
    assert bundle['features'] == spec['features']
    assert float(bundle['threshold']) == float(spec['threshold'])
    # Matches the frozen pipeline's numeric CSV reader.
    frame = pd.read_csv(args.input)
    if args.subset != 'all':
        if 'split' not in frame:
            raise ValueError('--subset requires the frozen split column')
        frame = frame.loc[frame.split == args.subset].copy()
    if frame.empty:
        raise ValueError('No input records')
    predictions = predict_frame(frame, bundle)
    predictions['analysis_branch'] = args.branch
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False, float_format='%.17g')
    audit = {'model_sha256': hashlib.sha256(model_path.read_bytes()).hexdigest(),
             'specification_sha256': hashlib.sha256(spec_path.read_bytes()).hexdigest(),
             'input_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
             'output_sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(),
             'analysis_branch': args.branch, 'records': len(frame), 'fit_performed': False,
             'classifier_features': bundle['features'], 'raw_laboratory_donor_count': len(bundle['preprocessor'].labs),
             'warning_scope': 'Research model; forward development predictions are not OOF. Exploratory branch was selected using the same 450 records.'}
    args.output.with_suffix('.audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'status': 'complete', 'records': len(frame), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
