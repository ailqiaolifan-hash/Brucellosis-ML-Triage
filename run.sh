#!/usr/bin/env bash
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
book="$(realpath "${1:?Supply the S1-S7 workbook}")"
test -f "$book"
umask 077
work="${2:-$PWD/analysis_output}"
mkdir "$work"
cd "$work"
export DATA="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p benchmark selection models predictions metrics tuning nested
python "$src/prepare.py" "$book"
for step in benchmark forward develop score stats check nested drops prepare_figure_inputs; do
  python "$src/$step.py"
done
Rscript "$src/00_generate_all_figures.R" "$PWD"
