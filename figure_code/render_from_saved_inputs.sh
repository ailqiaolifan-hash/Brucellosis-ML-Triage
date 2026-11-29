#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 1 ]; then
  printf '%s\n' 'Usage: bash render_from_saved_inputs.sh OUTPUT_DIRECTORY [DPI]' >&2
  exit 2
fi
figure_output=$1
figure_dpi=${2:-600}
figure_script_dir=$(cd "$(dirname "$0")" && pwd)
figure_python=${CODEX_PRIMARY_RUNTIME_PYTHON:-python3}
figure_rscript=${BVI_RSCRIPT:-Rscript}
# All model outputs are already frozen in inputs. No analysis source tree,
# training operation, or imputation operation is used here.
# Separate R processes prevent Cairo font-metric carry-over across PDF and
# high-resolution raster devices while preserving every template coordinate.
for figure_fmt in pdf png tiff; do
  BVI_FIGURE_FORMATS=$figure_fmt "$figure_rscript" "$figure_script_dir/render_main_figures.R" "$figure_script_dir/inputs" "$figure_output" "$figure_dpi"
  BVI_FIGURE_FORMATS=$figure_fmt "$figure_rscript" "$figure_script_dir/render_supplementary_figures.R" "$figure_script_dir/inputs" "$figure_output" "$figure_dpi"
done
"$figure_python" "$figure_script_dir/finalize_and_check_figures.py" "$figure_output" --inputs "$figure_script_dir/inputs" --qa "$figure_output/qa" --dpi "$figure_dpi" --saved-inputs-only
