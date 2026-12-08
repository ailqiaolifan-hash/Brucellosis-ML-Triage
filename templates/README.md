# Private input schemas (headers only)

Place authentic files outside the repository, then run `prepare_private_inputs.py`. Frozen sample and fold allocations are not supplied in this public release.

Field notes:

- `patient_id`: record identifier.
- `patient_key`: patient linkage key used for grouped cross-validation and clustered bootstrap (hospital-verified patient identity).
- `group`: B = brucellosis, F = fever controls, J = arthritis controls.
- `y`: 1 for B, 0 for F/J.
- `split`: development or validation.
- `sex_male`: 0/1; `age_num`: age in years (adult cohort).
- Laboratory fields: 43 raw assays in canonical source units; blanks denote missing values.
- Observed derived indices: NLR, LMR, PLR, SII, SIRI, NMR (NMR = NEUT#/MONO#).
- `templates/clinical_metadata.csv` includes descriptive fields such as ICD-10 / reporting category (hospital-verified); these fields are not used for model training, feature selection, or KNN imputation.

Do not commit populated templates. See `resources/feature_dictionary.csv` for feature names and units.
