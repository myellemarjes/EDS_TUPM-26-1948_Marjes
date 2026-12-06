# AIP-03 — Confidence Calibration Analytics

A Flask research dashboard for Pillar 8, Concept 3. The project retains the Flask/SQLAlchemy/Flask-Login foundation and adds a reproducible data-analysis pipeline.

## Important approval note

The pipeline currently applies the **proposed** unique filter `school == "GP"` to the UCI Portuguese student-performance data. This is a meaningful school/site subset, but it is **not represented as instructor-approved**. Obtain approval before final submission. If another filter is approved, update `UNIQUE_FILTER` in `analysis/pipeline.py`, rerun the pipeline, and regenerate the paper's results.

## Dataset

- File: `data/student-por.csv`
- Delimiter: semicolon (`;`)
- Source: UCI Machine Learning Repository, Student Performance dataset (Portuguese-language school data).
- Target: pass when final grade `G3 >= 10` (grade scale 0–20).
- Predictors exclude `G1`, `G2`, and `G3` to avoid target leakage.
- This dataset is an educational demonstration dataset; results should not be used to make decisions about individual students.

Verify the current dataset source/license and redistribution terms before publishing the CSV in a public repository.

## Setup

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Set a persistent secret key before deployment (the built-in development fallback is not safe for deployment):

```bash
# Windows PowerShell
$env:SECRET_KEY = "replace-with-a-long-random-secret"
# macOS/Linux
export SECRET_KEY="replace-with-a-long-random-secret"
```

Run:

```bash
python app.py
```

Open `http://127.0.0.1:5000`, create an account, and sign in. The research dashboard and all data outputs are protected by Flask-Login. Research outputs are generated on first access and can be regenerated using **Run / Refresh Analysis**.

## Pipeline

`analysis/pipeline.py` separates data work from Flask routes and contains functions for loading, filtering, cleaning, descriptive statistics/outlier assessment, model fitting, calibration metrics, correlations, static graph generation, and animation export.

Outputs are written to:

- `outputs/cleaned_filtered_data.csv`
- `outputs/test_predictions.csv`
- `outputs/tables/analysis_results.json`
- `outputs/static/` (three PNG figures)
- `outputs/animations/` (two standalone HTML animations)

The protected Flask routes serve outputs only to authenticated users.

## Method notes

- Split: stratified 75/25 holdout, random state 42.
- Model: Logistic Regression with numeric scaling, categorical one-hot encoding, and imputation pipelines.
- Positive class: pass (`G3 >= 10`); decision threshold 0.50.
- ECE/MCE use top-class confidence and correctness in equal-width bins; Brier score uses positive-class probabilities.
- Descriptive standard deviation and variance are sample estimates (`ddof=1`). IQR outliers are flagged and counted, not silently removed.
- Group comparison is by the dataset's sex category within the held-out test predictions; it is descriptive, not causal.
- The two animations show confidence-bin progression and category-group comparison. Their frames are categorical/cumulative, not chronological.

## Before submission

1. Obtain instructor approval for the unique filter and record the approval in the paper.
2. Confirm the dataset citation/license and whether the CSV may be redistributed.
3. Set a real secret key outside source control.
4. Test registration, duplicate registration, login failures, logout, protected routes, refresh, CSV downloads, and animation playback.
5. Re-run the pipeline after any filter/data change and update the paper to match.
6. Add your official student details and repository URL to the paper/README.
