# Interpretable machine learning using routine laboratory data for opportunistic identification and clinical triage of human brucellosis

Public companion source code for the manuscript above. The repository reproduces the formal analysis pipeline on authorized private inputs: preprocessing and inflammation indices, fold-local Z-score standardization with distance-weighted KNN imputation (k = 15), comparison of ten machine-learning algorithms, greedy forward feature selection with the one-standard-error rule, Optuna hyperparameter optimization, conditional nested cross-validation, final XGBoost training with internal validation, and ROC / PR / calibration / DCA / SHAP analyses, plus subgroup, ablation and complete-case sensitivity analyses and manuscript figure code.

## Requirements

- Python 3.12 (archived: 3.12.14) with packages in `formal/requirements_locked.txt`
- R 4.5 (figures; base `grid` / Cairo devices) and a system font
- Optional figure QA packages listed in `execution_environment.json` (Pillow, PyMuPDF, pypdf)

```bash
python -m pip install -r formal/requirements_locked.txt
```

## Input data

Patient-level data are **not** distributed. Authorized custodians must supply the frozen inputs matching the header-only schemas in `templates/` (see `templates/README.md`). File digests in `formal/benchmark/search_protocol.json` verify the original cohort and locked split/fold files.

Important modelling distinction:

- Preprocessing / KNN donor panel: **43** raw laboratory variables (plus age and sex; six derived inflammation indices are computed from observed counts where defined).
- Final primary classifier: the **eight** features selected by greedy forward selection with the one-SE rule (after development-set tuning). The eight-feature model does **not** remove the 43-variable KNN donor panel used during imputation.

`patient_key` is the hospital-verified patient linkage key used for grouped cross-validation (`StratifiedGroupKFold`) and clustered bootstrap. ICD classification and patient identity have been verified by the hospital; descriptive ICD fields in clinical metadata are not used for training, feature selection or imputation.

## How to run

```bash
python prepare_private_inputs.py --private-input-dir /local/private/frozen_inputs
BRUCELLOSIS_WORKERS=4 bash formal/run_all.sh
BVI_FIGURE_FONT='Liberation Sans' bash figure_code/run_figures.sh . figures 600
```

`formal/run_all.sh` runs the formal benchmark, verified OOF export, feature selection and tuning, conditional nested evaluation, final evaluation (ROC/PR/calibration/DCA/SHAP, subgroups, ablations, complete-case), nested/DCA summaries, locked-model checks, descriptive tables and numerical audits. Figure contracts are documented in `figure_code/INPUT_CONTRACT.md`.

After an authorized run, predictions with a locally generated model:

```bash
python formal/code/predict.py --input /local/private/new_observations.csv --branch primary --output /local/private/predictions.csv
```

Input columns follow `prediction_input_template.csv` (43 labs, age, sex). Do not upload predictions or fitted model objects.

### Validation-set role

Model choice, feature selection, imputation settings and thresholds are determined on the **development** set (grouped CV / repeated CV). The same-center **validation** set is used for **performance evaluation** of the locked primary model. It was historically examined and must not be described as a never-inspected external test set; it is not used for choosing the model, parameters, k or threshold (`formal/benchmark/search_protocol.json`, `test_use`).

## Data availability and license

Clinical data remain under institutional control; this release does not authorize redistribution of patient-level records, fitted imputers/models or individual predictions. No license is assigned until the authors confirm publication rights and choose a license.
