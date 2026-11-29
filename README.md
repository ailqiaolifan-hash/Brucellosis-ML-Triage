# Routine laboratory-based machine learning for brucellosis triage

Source-code release for the revised manuscript, **Interpretable machine learning using routine laboratory data for opportunistic identification and clinical triage of human brucellosis**. This archive contains the 10-algorithm benchmark, grouped cross-validation, fold-local Z-score and distance-weighted KNN imputation (k=15), greedy forward selection with the one-standard-error rule, repeated-CV Optuna tuning, frozen-model validation, SHAP, calibration, DCA, complete-case and demographic/control-type subgroup analyses, and R figure code.

## Data privacy and scope

No patient-level records, labels linked to records, clinical metadata, fitted preprocessing objects, model weights, SHAP arrays, individual predictions, fold assignments, or checkpoint files are distributed. In particular, a fitted KNN imputer can contain the underlying training feature matrix. **Do not commit those files or fitted model bundles.** File-level SHA-256 digests in `search_protocol.json` verify the authorized frozen inputs; they are not patient identifiers. The feature dictionary lists variable names and units only. Templates contain headers only. This release does not authorize sharing clinical data; consult the ethics approval, data-sharing rules and journal policy. No license is assigned until the authors confirm publication rights and choose a license.

## Environment

The archived environment was Python 3.12.14 and R 4.5.0 (CPU). Install the pinned dependencies with `python -m pip install -r formal/requirements_locked.txt`. Figure validation additionally uses Pillow, PyMuPDF and pypdf (see `execution_environment.json`); R uses base grid/Cairo with a locally installed font. The public version does not distribute font binaries. Use Linux or another environment with compatible dependencies. Runtime can be substantial.

## Reproduction with authorized private inputs

This is **not a standalone data-inclusive reproduction bundle**. The original algorithms and checks are intentionally tied to the frozen 1,522-record cohort and its group/fold allocations. The required CSVs and exact column headers are documented in `templates/`. The files must be supplied by an authorized data custodian; a new dataset is not an exact replication and must not be passed off as one. Do not fill the templates with fabricated data.

```bash
python prepare_private_inputs.py --private-input-dir /local/private/frozen_inputs
BRUCELLOSIS_WORKERS=4 bash formal/run_all.sh
BVI_FIGURE_FONT='Liberation Sans' bash figure_code/run_figures.sh . figures 600
```

The prepare script checks the original hashes for the observed cohort and the three locked split/fold files. `formal/run_all.sh` regenerates benchmark outputs, a verified OOF export, selection and tuning, conditional nested evaluation, final evaluation, sensitivity analyses, descriptive tables and numerical audits. The two additional private input files (clinical metadata and repeat fold assignments) must also be authentic and match the original record keys; they are not published. The source code expects the 43 raw lab inputs, six derived indices, age/sex and the frozen grouping fields. Table 1 uses observed values before imputation. The eight classifier features do not eliminate the 43-variable KNN donor panel. Some historical clinical audit / descriptive files cannot be reconstructed without the hospital's source documentation; the public descriptive script skips absent historical copies rather than inventing them.

The final primary model is selected using development CV; its repeated development OOF estimates are conditional on the selected specification. The conditional nested analysis repeats selection/tuning within outer training partitions for the selected algorithm family. The same-center internal validation set was historically examined; do not claim it is a never-inspected external test set. The optional historical exploratory branch (`BRUCELLOSIS_EXPLORATORY=1`) is separate, is off by default, and is not independent validation or the manuscript primary result. It is included for methodological transparency, without its results. The final model is a single fit, not an ensemble.

## Predict using a locally generated model

After a successful authorized run, `formal/code/predict.py` loads the locally generated model and preprocessing artifact. Its input format is `prediction_input_template.csv` (43 lab variables, age and sex). The example command below uses only your own local authorized input. Do not upload generated predictions or model bundles.

```bash
python formal/code/predict.py --input /local/private/new_observations.csv --branch primary --output /local/private/predictions.csv
```

## Source release changes and validation limits

The original model-fitting and evaluation Python sources are retained. Public packaging adds an input installer and a verified ten-model OOF export adapter; `run_all.sh` invokes these derived-export/descriptive stages. Descriptive code skips unavailable legacy clinical-audit copies, and R uses system fonts. The archived extended audit and historical report-production/workbook scripts, private report documents and results are not distributed. Public source packaging was checked for Python syntax, shell syntax, and confidential-file exclusions. The new OOF export adapter was tested against the private archived completed checkpoints: the 10 rankings, 50 fold metrics and 10,720 OOF predictions matched the corresponding archived values within 1e-12. A new full CPU training run and R rendering were not executed as part of packaging. The repository is research code, not a clinical diagnostic device. Before uploading, review `git status --short`, inspect staged contents, and obtain all authors' approval. Git ignore rules reduce accidental commits but are not a substitute for checking staged files.
