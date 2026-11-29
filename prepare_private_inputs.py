#!/usr/bin/env python3
"""Copy authorized, exact frozen inputs locally. Never upload them."""
import argparse, hashlib, json, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
NAMES=['cohort_observed.csv','clinical_metadata.csv','frozen_split.csv','frozen_outer_folds.csv','source_inner_fold_assignments.csv','source_repeat_fold_assignments.csv']
HASHES={'cohort_observed.csv':'data_sha256','frozen_split.csv':'split_sha256','frozen_outer_folds.csv':'outer_folds_sha256','source_inner_fold_assignments.csv':'inner_folds_sha256'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--private-input-dir',required=True,type=Path);a=p.parse_args()
 protocol=json.loads((ROOT/'formal/benchmark/search_protocol.json').read_text())
 for name in NAMES:
  path=a.private_input_dir/name
  if not path.is_file(): raise FileNotFoundError(path)
  if name in HASHES and hashlib.sha256(path.read_bytes()).hexdigest()!=protocol[HASHES[name]]: raise ValueError('Frozen input hash mismatch: '+name)
 for name in NAMES:
  source=a.private_input_dir/name
  target=ROOT/'formal/input'/name
  if source.resolve()!=target.resolve(): shutil.copy2(source,target)
  if name in ['frozen_split.csv','frozen_outer_folds.csv','source_inner_fold_assignments.csv']: shutil.copy2(target,ROOT/'formal/benchmark'/name)
 print('Private inputs prepared locally. Do not commit them.')
if __name__=='__main__': main()
