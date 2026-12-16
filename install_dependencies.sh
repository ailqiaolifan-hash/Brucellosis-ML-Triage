#!/usr/bin/env bash
set -euo pipefail
python -m pip install joblib==1.5.3 lightgbm==4.7.0 numpy==2.3.5 optuna==5.1.0 pandas==2.2.3 scikit-learn==1.8.0 scipy==1.17.0 threadpoolctl==3.6.0 xgboost-cpu==3.4.1 openpyxl
Rscript -e 'if (!requireNamespace("svglite", quietly=TRUE)) install.packages("svglite", repos="https://cloud.r-project.org"); stopifnot(capabilities("cairo"))'
