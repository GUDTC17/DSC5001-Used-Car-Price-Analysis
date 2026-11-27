# Used-Car Listing Price Analysis

**Course:** DSC5001 Statistical Machine Learning  
**Team:** McDonald's Lovers

## Team members and division of work

- **Person A — Yuan Feng (Student ID: 60389567):** Data preparation, data cleaning, feature engineering, fixed train/test split, and exploratory data analysis.
- **Person B — Kexin Fu (Student ID: 60348247):** Interpretable statistical modelling, including OLS, Lasso, spline-based models, coefficient analysis, and model diagnostics.
- **Person C — Yitong Xie (Student ID: 60350673):** Predictive modelling, cross-validation and tuning, model comparison, robustness checks, and prediction intervals.
- **Person D — Simeng Ni (Student ID: 60413258):** SHAP, ICE, ALE, partial-dependence analysis, model diagnostics, and cross-model result comparison.

This repository contains the complete code and generated outputs for our group project on used-car listing-price prediction. The project combines data preparation, interpretable statistical modelling, predictive machine learning, uncertainty quantification, and SHAP-based model explanation.

## Research questions

1. Which observed vehicle characteristics are most strongly associated with advertised asking price?
2. How is asking price associated with vehicle age and mileage?
3. After controlling for observed specifications, how is reported accident history associated with asking price?
4. How accurately can statistical and machine-learning models predict used-car asking prices and prediction ranges?

The target is the advertised asking price, not the final transaction price. Results should therefore be interpreted as predictive associations rather than causal effects.

## Repository structure

```text
project/
|-- README.md
|-- requirements.txt
|-- person_a_deliverables/
|   |-- person_a_cleaning_pipeline.py
|   |-- used_cars.csv
|   |-- train_clean_unimputed.csv
|   |-- test_clean_unimputed.csv
|   |-- data_dictionary.csv
|   `-- figures/
|-- person_b_deliverables/
|   |-- person_b_stats_models.py
|   |-- person_b_model_comparison.csv
|   `-- figures_b/
|-- person_c_deliverables/
|   |-- person_c_prediction_models.py
|   |-- person_c_report.md
|   |-- result_CSV/
|   `-- figures_c/
`-- person_d_deliverables/
    |-- person_d_explainability.py
    |-- person_d_figures.py
    |-- index.html
    |-- figure_manifest.json
    |-- tables/
    `-- figures_d/
```

## Components

### Person A: data preparation and exploratory analysis

`person_a_cleaning_pipeline.py` reads the raw Kaggle data, checks missing values and unusual observations, parses numeric and engine-related fields, creates derived variables, and establishes the fixed training/test split. It also generates the data dictionary, summary files, and exploratory figures.

Key outputs used by the rest of the project are:

- `train_clean_unimputed.csv`: 3,205 training listings;
- `test_clean_unimputed.csv`: 803 held-out test listings;
- `data_dictionary.csv`: definitions and treatments for project variables;
- `figures/`: exploratory data-analysis figures.

### Person B: interpretable statistical models

`person_b_stats_models.py` fits and compares OLS, Lasso, GAM spline, and EBM-style main-effect models. It produces coefficient estimates, robust confidence intervals, feature-importance results, age and mileage curves, multicollinearity diagnostics, and held-out performance comparisons.

### Person C: predictive models and uncertainty

`person_c_prediction_models.py` fits OLS and Elastic Net baselines together with Random Forest, XGBoost, and LightGBM models. Tree models are tuned using cross-validation on the training set. The script also performs grouped validation, sensitivity analysis for extreme prices, permutation importance, partial-dependence analysis, and conformal prediction intervals.

Set the environment variable `PERSON_C_FAST=1` for a short smoke test. The full tuning run uses 30 randomized-search iterations and may take substantially longer.

### Person D: model explanation and result integration

`person_d_explainability.py` reproduces the tuned XGBoost model and computes exact TreeSHAP values, aggregated business-feature importance, local explanations, SHAP interactions, ICE, ALE, and two-dimensional partial dependence.

`person_d_figures.py` uses the cached explanation results to generate the final explanation and diagnostic figures. Open `person_d_deliverables/index.html` to view the full figure gallery. The corresponding numerical tables are stored in `person_d_deliverables/tables/`.

## Software setup

Python 3.10 or later is recommended. From the repository root, create an isolated environment and install the dependencies:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Reproducing the analysis

The submitted repository already contains the final cleaned data, result tables, and figures used in the presentation. They can be inspected without rerunning the computationally intensive model searches.

For a complete rerun, use the following logical order:

1. `person_a_cleaning_pipeline.py`
2. `person_b_stats_models.py`
3. `person_c_prediction_models.py`
4. `person_d_explainability.py`
5. `person_d_figures.py`

All scripts now use paths relative to their own locations and the submitted folder names. Keep the four `person_*_deliverables` folders together under the project root when rerunning the workflow. No machine-specific absolute path is required.

The final D tables and figures included in this submission are the outputs used in the presentation.

## Reproducibility and leakage control

- The data split is fixed with random seed 42.
- The same 3,205 training and 803 test listings are used across all modelling components.
- The target is `log_price = log(1 + price)` for the primary model comparisons.
- Imputation and encoding are learned from training data only.
- Predictive-model tuning uses cross-validation on the training set.
- The held-out test set is used for final assessment and explanation.
- Record identifiers, the target transformation, and modelling inclusion flags are not used as predictors.

## Main generated results

- Person A: cleaned data, data-quality reports, and exploratory figures.
- Person B: interpretable-model comparisons, coefficients, confidence intervals, and smooth age/mileage curves.
- Person C: tuned model comparisons, grouped validation, prediction intervals, and robustness checks.
- Person D: SHAP tables, explanation figures, residual diagnostics, and the HTML figure gallery.

## Data source

T. Najib, *Used Car Price Prediction Dataset*, Kaggle:  
https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset

The dataset contains 4,009 used-car listings and 12 original variables. The copy included in this repository is used solely to reproduce the course project.

## Notes

- Generated figures and CSV files are included so the reported results can be checked without retraining every model.
- `_cache.pkl` is an intermediate cache created by the Person D explanation script. It is not a substitute for the source code.
- Results involving age or mileage describe cross-sectional predictive relationships, not true longitudinal depreciation or causal effects.
