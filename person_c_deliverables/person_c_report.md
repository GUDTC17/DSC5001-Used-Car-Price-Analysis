# Person C — Prediction Models Report

Used-car listing price: tree ensembles, tuning, accuracy, and price ranges.

Script: `person_c_prediction_models.py`. Run it from the project root or this folder. It takes about 18 minutes on a laptop, mostly LightGBM tuning; `PERSON_C_FAST=1` gives a quick smoke test. Console output from the last run is in `run_log.txt`.

> **Revised version.** All numbers were regenerated on Person A's corrected data: electric cars are recovered as a fuel type, more cylinder and displacement values are parsed, and `has_clean_title` is now 1 = stated, 0 = not stated. The train/test split is unchanged. The comparison rows for Person B come from Person B's corrected pipeline, including the fixed EBM (now Person B's most accurate model). The previous version is kept in `_backup_before_fix/person_c_deliverables/`.

## 1. Setup

- **Data**: Person A's split, 3,205 training and 803 test listings (`analysis_included` rows only). The target is `log_price` = log(1 + price), the same as Person B. Predictions are back-transformed with `expm1`.
- **Leakage control**: imputation, one-hot grouping and target encoding all sit inside a scikit-learn `Pipeline`. They are re-fitted inside every CV fold and, for the final model, fitted on training data only. `record_id`, `log_price` and `analysis_included` are never used as predictors.
- **Features**:
  - Numeric (median imputation plus missing-value indicators): age, mileage, miles per year, horsepower, displacement, cylinders, forced induction, number of transmission speeds, accident flag, clean-title flag.
  - Low-cardinality categoricals (one-hot; levels with fewer than 15 training rows are pooled): brand, fuel type, transmission type, exterior colour, interior colour.
  - `brand_model`, about 1,500 levels: regularised out-of-fold target encoding (`TargetEncoder`, internal 5-fold cross-fitting, automatic shrinkage), as described in the proposal.
- **Models**:
  - Baselines on the same features: OLS and Elastic Net. Elastic Net is the proposal's method; Person B used Lasso.
  - Tree ensembles: Random Forest, XGBoost and LightGBM, each tuned with a 30-iteration randomised search and 5-fold CV on the training data.
  - The average of the three tree models.
- **Model selection** used CV on the training data only. The test set was used once, for the final numbers.

## 2. Accuracy (test set, n = 803)

| Model | R² (log) | RMSE (log) | Median abs. % error | Within ±20% | MAE (USD) |
|---|---|---|---|---|---|
| **XGBoost (tuned)** | **0.904** | **0.259** | **12.8%** | 67.4% | $9,460 |
| Tree average | 0.904 | 0.259 | 13.3% | **69.0%** | **$9,438** |
| LightGBM (tuned) | 0.899 | 0.266 | 13.7% | 67.9% | $9,594 |
| Random Forest (tuned) | 0.885 | 0.283 | 14.8% | 64.4% | $10,135 |
| OLS baseline (C features) | 0.855 | 0.318 | 18.4% | 53.3% | $12,093 |
| Elastic Net (C features) | 0.855 | 0.318 | 18.8% | 53.3% | $11,940 |
| Person B — EBM | 0.843 | 0.331 | 19.0% | – | $12,407 |
| Person B — GAM | 0.828 | 0.346 | 19.8% | – | $13,079 |
| Person B — OLS | 0.814 | 0.361 | 20.5% | – | $13,310 |

- **XGBoost is the most accurate single model.** It cuts log-RMSE by about 22% compared with Person B's best interpretable model, the EBM (0.259 against 0.331). It was also the best model in training-set CV (RMSE 0.275, against 0.278 for LightGBM and 0.308 for Random Forest), so the choice does not rely on the test set. This supports the proposal's expectation that ensemble models outperform linear baselines.
- **The tree average performs about the same as XGBoost.** It matches XGBoost on log-scale R² and is marginally better on MAE and the ±20% share. Because it was not the model chosen in CV, XGBoost remains the headline model.
- **The `brand_model` encoding helps even the linear model.** The OLS baseline here reaches R² 0.855, against 0.814 for Person B's OLS. Model and trim carry signal that brand-level dummies miss.
- **Dollar scale.** The proposal asks for USD metrics. On the full test set, XGBoost has R² 0.39 and RMSE $61.5k in USD. A single $1.95M Bugatti Veyron, predicted at roughly $0.2M, drives most of that error; Person A flagged it for review but kept it. Without that listing (n = 802), XGBoost reaches R² 0.790, RMSE $18.6k and MAE $7.4k in USD (`person_c_model_comparison_excl_extreme_price.csv`). **The final report should show both versions.**

## 3. Robustness: unfamiliar car models

| Model | Random 5-fold R² | Grouped by `brand_model` R² | Test: seen model R² | Test: unseen model R² (n = 251) |
|---|---|---|---|---|
| XGBoost | 0.894 | 0.857 | 0.907 | 0.898 |
| LightGBM | 0.892 | 0.855 | 0.900 | 0.896 |
| Random Forest | 0.868 | 0.822 | 0.888 | 0.880 |
| Elastic Net | 0.818 | 0.777 | 0.867 | 0.836 |

- 31% of test listings (251 of 803) have a `brand_model` that never appears in training, which is why this check matters.
- Accuracy drops when the model or trim is new: by 0.04–0.05 R² in grouped CV, and by 0.01–0.03 R² on the unseen test cars (only 0.009 for XGBoost).
- Even on unseen models, XGBoost still beats every linear model on seen models.

## 4. A price range instead of one number

Both interval methods use split-conformal calibration. The calibration scores are out-of-fold residuals on the training data, so the test set is used only to check coverage.

| Method | Target | Test coverage | Coverage, unseen models | Median width |
|---|---|---|---|---|
| Absolute-residual conformal | 80% | 81.6% | 74.1% | $17.8k |
| Quantile XGBoost + conformal (CQR) | 80% | 82.9% | 81.3% | $18.9k |
| Absolute-residual conformal | 90% | 92.2% | 88.0% | $27.4k |
| Quantile XGBoost + conformal (CQR) | 90% | 92.2% | 90.8% | $28.9k |

- **Both methods meet the target coverage on the test set as a whole.**
- **CQR is recommended.** Its width adapts to each car (wider for rare or expensive cars), and it keeps its coverage on unseen models: 81% against 74% at the 80% target.
- **The ranges are wide.** A median 90% range of about ±50% of the predicted price is an honest reflection of how much asking prices vary for cars with the same listed specs.
- The 80% and 90% CQR ranges come from separately fitted quantile models. Where needed, the 90% range is widened to contain the 80% range, so the two are always nested.
- Per-car point predictions with 80% and 90% ranges are in `person_c_test_predictions_with_intervals.csv`.

## 5. What drives the predictions (hand-off to Person D)

**Permutation importance** for XGBoost, measured as the drop in test R² when one feature is shuffled:

| Feature | Drop in R² |
|---|---|
| mileage | 0.28 |
| age | 0.18 |
| horsepower | 0.13 |
| `brand_model` | 0.08 |
| displacement | 0.05 |
| brand | 0.04 |
| cylinders | 0.02 |
| each remaining feature | < 0.01 |

The same four numeric features lead Person B's EBM ranking. There, age and mileage are nearly tied (0.28 and 0.26), with age slightly ahead.

**Partial dependence** (`fig_c4`), price relative to a new car or to zero miles:

| Curve | Point | Random Forest | XGBoost | LightGBM |
|---|---|---|---|---|
| Mileage | 25k miles | −34% | −34% | −35% |
| Mileage | 100k miles | −59% | −57% | −58% |
| Mileage | 250k miles | −67% | −70% | −72% |
| Age | 5 years | −7% | −15% | −18% |
| Age | 10 years | −26% | −36% | −40% |
| Age | 20 years | −39% | −50% | −52% |

- **Mileage.** All three tree models agree closely. The curve flattens beyond about 150k miles, the same diminishing-returns shape that Person B found.
- **Age.** The steepest decline is in years 1–12, followed by a plateau. Random Forest gives a flatter curve because age and mileage are strongly correlated.
- **How to read these curves.** Like Person B's Figures 3–4, they show the effect of one variable with the other held at its observed value. The tree models show no early rise with age, although Person B's additive age curve does show one. Both reports agree that depreciation is steep in the first decade. For "how a typical car loses value", use Person B's typical-use curve (Figure 5 of Person B's report): about −40% after 5 years and −67% after 10.
- **Caveat.** Partial dependence plots average over unrealistic combinations, such as a 1-year-old car with 200k miles. They show predictive associations only.

**Accident history** (research question 3, model-based view). Setting the accident flag to "yes" versus "no" for the same car, all else equal, changes the predicted price by:

| Model | Mean predicted difference |
|---|---|
| XGBoost | −3.8% |
| LightGBM | −5.5% |
| Random Forest | −0.9% |
| OLS baseline | −6.3% |

The formal estimate with a confidence interval is Person B's OLS result: **−8.6% (95% CI −11.4% to −5.6%)**. All models agree the association is negative and small compared with age, mileage and model. The permutation importance of the accident flag is close to zero, partly because a −5% shift is small next to the spread in prices.

## 6. Limitations

- **SHAP.** SHAP plots are Person D's task, and `shap` is not installed in this environment.
- **Back-transformation.** `expm1` of a log prediction estimates the median price rather than the mean, so USD metrics slightly understate mean price levels. No smearing correction was applied.
- **Data.** The data are cross-sectional asking prices, so all effects are predictive associations, not causal depreciation.
- **Run time.** LightGBM tuning is the slowest step (about 12 minutes).

## 7. Files

- **Script:** `person_c_prediction_models.py`
- **Comparison tables:**
  - `person_c_model_comparison.csv` (includes Person B's rows)
  - `person_c_model_comparison_excl_extreme_price.csv`
  - `person_c_cv_tuning_results.csv` (best hyper-parameters)
  - `person_c_group_validation.csv`
- **Price ranges:**
  - `person_c_prediction_intervals_summary.csv`
  - `person_c_test_predictions_with_intervals.csv`
- **Interpretation:**
  - `person_c_permutation_importance.csv`
  - `person_c_partial_dependence_age.csv`
  - `person_c_partial_dependence_mileage.csv`
  - `person_c_accident_effect.csv`
- **Figures** (`figures_c/`):
  - `fig_c1_model_comparison.png`
  - `fig_c2_pred_vs_actual_intervals.png`
  - `fig_c3_permutation_importance.png`
  - `fig_c4_partial_dependence.png`
  - `fig_c5_group_validation.png`
