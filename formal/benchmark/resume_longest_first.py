#!/usr/bin/env python3
"""Scheduling-only continuation: start long independent searches first.

All candidate generation, scoring, preprocessing, seeds, trial budgets, sampler
states and completion logic are delegated to the unchanged original benchmark.
No AUC is consulted when ordering tasks. Run after the previous executor exits.
"""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from concurrent.futures import ProcessPoolExecutor, as_completed
import joblib
import round2_stageB as b

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    out = Path(args.out)
    assert not (out / 'STOP').exists(), 'Remove the deliberate stop marker only after the prior executor has exited.'
    d, _, outer = b.load(args.input)
    lock = json.loads((out / 'locked_protocol.json').read_text())
    assert lock['protocol'] == b.P
    for name, digest in lock['code_sha256'].items():
        assert b.sha(b.H / name) == digest, 'Changed locked code: ' + name
    elapsed = {name: [] for name in b.MODELS}
    jobs = []
    for context in b.CTXS:
        for name in b.MODELS:
            folder = out / 'checkpoints' / context / name
            logs = b.readlog(folder / 'evaluations.jsonl')
            studyfile = folder / 'study.joblib'
            trials = b.trial_rows(joblib.load(studyfile)) if studyfile.exists() else []
            elapsed[name].extend(r['elapsed_s'] for r in logs + trials if r.get('state') == 'COMPLETE' and r.get('elapsed_s', 0) > 0)
            if (folder / 'complete.json').exists():
                continue
            grid_remaining = len(b.grid_points(name)) - sum(r['stage'] == 'grid' for r in logs)
            trial_remaining = b.BUDGET[name] - len(trials)
            default_remaining = int(not any(r['stage'] == 'default_inner' for r in logs))
            assert min(grid_remaining, trial_remaining) >= 0
            jobs.append({'context': context, 'algorithm': name, 'grid_remaining': grid_remaining,
                         'optuna_remaining': trial_remaining, 'default_remaining': default_remaining})
    for job in jobs:
        cost = median(elapsed[job['algorithm']]) if elapsed[job['algorithm']] else 1.0
        remaining = job['grid_remaining'] + job['optuna_remaining'] + job['default_remaining']
        job['estimated_remaining_seconds'] = cost * max(1, remaining) * (1.35 if job['context'] == 'full' else 1.0)
    jobs.sort(key=lambda j: -j['estimated_remaining_seconds'])
    b.js(out / 'scheduling_only_resume_plan.json', {
        'ordering_basis': 'remaining candidate count times observed runtime; no AUC-based ordering',
        'workers': args.workers, 'time_limit': None, 'original_protocol_unchanged': True,
        'scheduler_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'jobs': jobs})
    print('RESUMING', len(jobs), 'independent searches; original budgets unchanged', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=b.init, initargs=(d, outer, out, None)) as ex:
        futures = [ex.submit(b.lane, [(j['context'], j['algorithm'])]) for j in jobs]
        for future in as_completed(futures):
            future.result()
    b.summary(out, d)

if __name__ == '__main__':
    main()
