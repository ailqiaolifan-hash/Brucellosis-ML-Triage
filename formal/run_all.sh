#!/usr/bin/env bash
# Resume/reproduce the archived analysis. Uses the frozen source and split.
# Figure/report generation is documented separately in REPRODUCE.md.
set -euo pipefail
cd "$(dirname "$0")"
brucellosis_workers=${BRUCELLOSIS_WORKERS:-4}
brucellosis_python=${BRUCELLOSIS_PYTHON:-python3}
brucellosis_exploratory=${BRUCELLOSIS_EXPLORATORY:-0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# Existing valid contexts are reused. Selection aborts if any budget is unfinished.
"$brucellosis_python" benchmark/round2_stageB.py --input input/cohort_observed.csv --out analysis/benchmark --workers "$brucellosis_workers" --phase all
"$brucellosis_python" benchmark/export_verified_benchmark.py --project ..
"$brucellosis_python" code/selection.py --workers "$brucellosis_workers" --nested-full
"$brucellosis_python" ../qa/audit_completed_selection.py --project ..

# Primary specification is chosen by development CV. Every subsequent model
# is a single fit; repeated-CV averaging applies only to development OOF scores.
"$brucellosis_python" code/evaluate.py --comparators --workers "$brucellosis_workers"
"$brucellosis_python" code/additional_complete.py --workers "$brucellosis_workers"
"$brucellosis_python" code/additional_complete.py --nested-only
"$brucellosis_python" code/summarize_nested_selection.py
"$brucellosis_python" code/summarize_dca_grid.py
"$brucellosis_python" code/reproduce_locked_models.py --branch primary --refit

# Optional, explicitly distinct selection-set analysis requested by the author.
# It fits exactly the same frozen 100 candidates and never extends the search.
# Its selection-set AUC must not be reported as independent validation.
if [ "$brucellosis_exploratory" = "1" ]; then
  "$brucellosis_python" code/exploratory_validation_selection.py --workers "$brucellosis_workers"
  "$brucellosis_python" code/reproduce_locked_models.py --branch both --refit
fi

"$brucellosis_python" ../report_code/build_observed_tables.py
"$brucellosis_python" ../report_code/audit_saved_final.py ..
