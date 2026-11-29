#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 2 ]; then
  printf '%s\n' 'Usage: bash run_figures.sh PROJECT_DIRECTORY FIGURE_OUTPUT_DIRECTORY [DPI]' >&2
  exit 2
fi
figure_project=$1
figure_output=$2
figure_dpi=${3:-600}
figure_script_dir=$(cd "$(dirname "$0")" && pwd)
figure_python=${CODEX_PRIMARY_RUNTIME_PYTHON:-python3}
figure_rscript=${BVI_RSCRIPT:-Rscript}
"$figure_python" "$figure_script_dir/prepare_figure_inputs.py" --project "$figure_project" --output "$figure_script_dir/inputs"
for figure_fmt in pdf png tiff; do
  BVI_FIGURE_FORMATS=$figure_fmt "$figure_rscript" "$figure_script_dir/render_main_figures.R" "$figure_script_dir/inputs" "$figure_output" "$figure_dpi"
  BVI_FIGURE_FORMATS=$figure_fmt "$figure_rscript" "$figure_script_dir/render_supplementary_figures.R" "$figure_script_dir/inputs" "$figure_output" "$figure_dpi"
done
"$figure_python" "$figure_script_dir/finalize_and_check_figures.py" "$figure_output" --inputs "$figure_script_dir/inputs" --qa "$figure_project/qa" --dpi "$figure_dpi"
