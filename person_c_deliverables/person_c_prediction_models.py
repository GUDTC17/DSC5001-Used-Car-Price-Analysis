# -*- coding: utf-8 -*-
"""
person_c_prediction_models.py
Person C (Prediction person): accuracy-focused models for used-car price.

Proposal tasks covered here
  1. Fancier models: Random Forest, XGBoost, LightGBM (if installed).
  2. Hyper-parameter tuning with 5-fold CV on the TRAINING data only.
  3. High-cardinality `brand_model` handled with regularised out-of-fold
     target encoding (sklearn TargetEncoder cross-fits inside every fold).
  4. Held-out test evaluation: RMSE / MAE / R^2 on the ORIGINAL price scale
     (proposal requirement) and on the log scale (comparable with Person B).
  5. Robustness: GroupKFold by brand_model vs random KFold, plus test-set
     performance on brand_models never seen in training.
  6. A price RANGE, not just one number: split-conformal intervals
     (absolute-residual and conformalised quantile regression), with
     empirical coverage on the test set.
  7. Interpretation hand-offs for Person D: permutation importance, partial
     dependence for age / mileage, and the model-based conditional price
     difference associated with reported accidents (research question 3).

Data contract (from Person A)
  * train_clean_unimputed.csv / test_clean_unimputed.csv, analysis_included only.
  * record_id, log_price, analysis_included are never predictors.
  * Every imputer / encoder / grouping is fitted on training data (or inside
    CV folds) only.
"""

import os
import re
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNetCV, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GroupKFold, KFold, RandomizedSearchCV,
                                     cross_val_predict, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from scipy.stats import loguniform, randint, uniform

from xgboost import XGBRegressor

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

warnings.filterwarnings("ignore", category=UserWarning)
SEED = 42
N_JOBS = -1
FAST = os.environ.get("PERSON_C_FAST") == "1"   # quick smoke-test mode
N_ITER = 6 if FAST else 30

# ----------------------------------------------------------------------
# 0. Paths (submitted project folder structure)
# ----------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_candidates = [os.path.join(os.path.dirname(_SCRIPT_DIR),
                            "person_a_deliverables")]
DATA = next((p for p in _candidates
             if os.path.exists(os.path.join(p, "train_clean_unimputed.csv"))), None)
if DATA is None:
    raise FileNotFoundError(
        "Could not find person_a_deliverables/train_clean_unimputed.csv "
        "in the project folder")
OUT = _SCRIPT_DIR
FIG = os.path.join(OUT, "figures_c")
os.makedirs(FIG, exist_ok=True)
print(f"[person_c] data   : {DATA}")
print(f"[person_c] output : {OUT}")
print(f"[person_c] LightGBM available: {HAS_LGBM}; fast mode: {FAST}")

# ----------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------
train = pd.read_csv(os.path.join(DATA, "train_clean_unimputed.csv"))
test = pd.read_csv(os.path.join(DATA, "test_clean_unimputed.csv"))
train = train[train["analysis_included"]].reset_index(drop=True)
test = test[test["analysis_included"]].reset_index(drop=True)

y_train = train["log_price"].to_numpy()      # log1p(price), as in Person A/B
y_test = test["log_price"].to_numpy()
price_test = test["price"].to_numpy()
groups_train = train["brand_model"].to_numpy()


# ----------------------------------------------------------------------
# 2. Features. Row-wise transforms only here; anything learned from the
#    data (category grouping, imputation, encoding) lives in the pipeline.
# ----------------------------------------------------------------------
def simplify_transmission(s):
    s = s.fillna("Unknown").str.upper()
    auto = s.str.contains("A/T|AUTOMATIC|CVT")
    man = s.str.contains("M/T|MANUAL")
    return pd.Series(np.where(auto, "Automatic",
                              np.where(man, "Manual", "Other/Unknown")),
                     index=s.index)


def transmission_speeds(s):
    def f(t):
        m = re.search(r"(\d+)\s*-?\s*SPEED", str(t).upper())
        return float(m.group(1)) if m else np.nan
    return s.map(f)


NUM = ["car_age_proxy", "mileage", "miles_per_year", "horsepower",
       "engine_displacement_l", "cylinders", "forced_induction",
       "trans_speeds", "has_reported_accident", "has_clean_title"]
LOW_CAT = ["brand", "fuel_type", "transmission_type", "ext_col", "int_col"]
HIGH_CAT = ["brand_model"]
FEATURES = NUM + LOW_CAT + HIGH_CAT


def build_features(df):
    X = pd.DataFrame(index=df.index)
    for c in ["car_age_proxy", "mileage", "miles_per_year", "horsepower",
              "engine_displacement_l", "cylinders", "has_reported_accident",
              "has_clean_title"]:
        X[c] = df[c].astype(float)
    X["forced_induction"] = df["forced_induction"].astype(float)
    X["trans_speeds"] = transmission_speeds(df["transmission"])
    X["brand"] = df["brand"].fillna("Unknown")
    X["fuel_type"] = df["fuel_type"].fillna("Unknown")
    X["transmission_type"] = simplify_transmission(df["transmission"])
    X["ext_col"] = df["ext_col"].fillna("Unknown")
    X["int_col"] = df["int_col"].fillna("Unknown")
    X["brand_model"] = df["brand_model"].fillna("Unknown")
    return X[FEATURES]


X_train = build_features(train)
X_test = build_features(test)


def make_preprocessor(scale=False):
    """Leakage-safe preprocessing; everything is learned in .fit().

    * numeric: median imputation + missing indicators
    * low-cardinality categoricals: one-hot, rare levels (<15 rows in the
      training fold) pooled into an 'infrequent' column, unseen -> ignored
    * brand_model (~1,500 levels): TargetEncoder. Its fit_transform uses
      internal 5-fold cross-fitting, so each training row gets an
      out-of-fold, shrunk (smooth='auto') encoding -> no target leakage.
    """
    num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    hi_steps = [("te", TargetEncoder(target_type="continuous", smooth="auto",
                                     cv=5, shuffle=True, random_state=SEED))]
    if scale:
        hi_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=15, sparse_output=False), LOW_CAT),
        ("hi", Pipeline(hi_steps), HIGH_CAT),
    ], verbose_feature_names_out=False)


# ----------------------------------------------------------------------
# 3. Metrics
# ----------------------------------------------------------------------
def evaluate(name, yhat_log, y_log=y_test, price=price_test):
    pred_price = np.expm1(yhat_log)
    ape = np.abs(pred_price - price) / price
    return {
        "model": name,
        "R2_log": r2_score(y_log, yhat_log),
        "RMSE_log": mean_squared_error(y_log, yhat_log) ** 0.5,
        "MAE_log": mean_absolute_error(y_log, yhat_log),
        "R2_price": r2_score(price, pred_price),
        "RMSE_price_USD": mean_squared_error(price, pred_price) ** 0.5,
        "MAE_price_USD": mean_absolute_error(price, pred_price),
        "MedAPE_pct": 100 * np.median(ape),
        "Within_10pct": 100 * np.mean(ape <= 0.10),
        "Within_20pct": 100 * np.mean(ape <= 0.20),
    }


CV = KFold(n_splits=5, shuffle=True, random_state=SEED)

# ----------------------------------------------------------------------
# 4. Baselines on the SAME features (so everything shares one scale)
# ----------------------------------------------------------------------
baselines = {
    "OLS_baseline": Pipeline([("pre", make_preprocessor(scale=True)),
                              ("m", LinearRegression())]),
    # The proposal names Elastic Net; Person B ran Lasso. Included here so
    # the final report can cite an Elastic Net number on the same split.
    "ElasticNet_CV": Pipeline([("pre", make_preprocessor(scale=True)),
                               ("m", ElasticNetCV(l1_ratio=[.1, .5, .7, .9, .95, 1],
                                                  cv=CV, max_iter=20000,
                                                  n_jobs=N_JOBS))]),
}

# ----------------------------------------------------------------------
# 5. Tree ensembles + randomised 5-fold CV tuning
# ----------------------------------------------------------------------
search_spaces = {
    "RandomForest": (
        RandomForestRegressor(n_estimators=300 if FAST else 600,
                              random_state=SEED, n_jobs=N_JOBS),
        {"m__max_features": uniform(0.2, 0.6),
         "m__min_samples_leaf": randint(1, 8),
         "m__max_depth": [None, 12, 20, 30]}),
    "XGBoost": (
        XGBRegressor(objective="reg:squarederror", tree_method="hist",
                     random_state=SEED, n_jobs=N_JOBS),
        {"m__n_estimators": randint(300, 1500),
         "m__learning_rate": loguniform(0.01, 0.15),
         "m__max_depth": randint(2, 8),
         "m__min_child_weight": loguniform(1, 20),
         "m__subsample": uniform(0.6, 0.4),
         "m__colsample_bytree": uniform(0.4, 0.6),
         "m__reg_lambda": loguniform(0.1, 20),
         "m__reg_alpha": loguniform(1e-3, 1)}),
}
if HAS_LGBM:
    search_spaces["LightGBM"] = (
        LGBMRegressor(random_state=SEED, n_jobs=N_JOBS, verbose=-1),
        {"m__n_estimators": randint(300, 1500),
         "m__learning_rate": loguniform(0.01, 0.15),
         "m__num_leaves": randint(8, 64),
         "m__min_child_samples": randint(5, 50),
         "m__subsample": uniform(0.6, 0.4),
         "m__subsample_freq": [1],
         "m__colsample_bytree": uniform(0.4, 0.6),
         "m__reg_lambda": loguniform(0.1, 20)})

fitted, cv_rows, test_rows, test_preds = {}, [], [], {}

for name, pipe in baselines.items():
    t0 = time.time()
    cvr = cross_validate(pipe, X_train, y_train, cv=CV,
                         scoring=["neg_root_mean_squared_error", "r2"])
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    cv_rows.append({"model": name,
                    "cv_RMSE_log": -cvr["test_neg_root_mean_squared_error"].mean(),
                    "cv_RMSE_log_sd": cvr["test_neg_root_mean_squared_error"].std(),
                    "cv_R2_log": cvr["test_r2"].mean(),
                    "best_params": "", "seconds": round(time.time() - t0, 1)})
    print(f"[person_c] {name:14s} CV RMSE_log={cv_rows[-1]['cv_RMSE_log']:.4f}")

for name, (est, space) in search_spaces.items():
    t0 = time.time()
    pipe = Pipeline([("pre", make_preprocessor()), ("m", est)])
    search = RandomizedSearchCV(pipe, space, n_iter=N_ITER, cv=CV,
                                scoring="neg_root_mean_squared_error",
                                random_state=SEED, n_jobs=1,
                                refit=True, return_train_score=False)
    search.fit(X_train, y_train)
    fitted[name] = search.best_estimator_
    i = search.best_index_
    best_r2 = cross_validate(search.best_estimator_, X_train, y_train, cv=CV,
                             scoring="r2")["test_score"].mean()
    cv_rows.append({"model": name,
                    "cv_RMSE_log": -search.cv_results_["mean_test_score"][i],
                    "cv_RMSE_log_sd": search.cv_results_["std_test_score"][i],
                    "cv_R2_log": best_r2,
                    "best_params": {k.replace("m__", ""): (round(v, 4) if isinstance(v, float) else v)
                                    for k, v in search.best_params_.items()},
                    "seconds": round(time.time() - t0, 1)})
    print(f"[person_c] {name:14s} CV RMSE_log={cv_rows[-1]['cv_RMSE_log']:.4f} "
          f"({cv_rows[-1]['seconds']}s)")

cv_tbl = pd.DataFrame(cv_rows).sort_values("cv_RMSE_log")
cv_tbl.to_csv(os.path.join(OUT, "person_c_cv_tuning_results.csv"), index=False)

# Simple ensemble: average of the tuned tree models (chosen before test use)
tree_names = list(search_spaces)
for name, m in fitted.items():
    test_preds[name] = m.predict(X_test)
test_preds["Ensemble_mean_trees"] = np.mean([test_preds[n] for n in tree_names], axis=0)

for name, p in test_preds.items():
    test_rows.append(evaluate(name, p))
test_tbl = pd.DataFrame(test_rows)

# Model selection is by CV on TRAIN, never by the test score.
best_name = cv_tbl.loc[cv_tbl["model"].isin(tree_names)].iloc[0]["model"]
best_model = fitted[best_name]
print(f"[person_c] best tree model by CV: {best_name}")

# Attach Person B's reported test results (log scale only) for one table
b_path = os.path.join(os.path.dirname(OUT), "person_b_deliverables",
                      "person_b_model_comparison.csv")
if os.path.exists(b_path):
    b = pd.read_csv(b_path).rename(columns={"R2_log_price": "R2_log"})
    b["model"] = "PersonB_" + b["model"]
    test_tbl = pd.concat([test_tbl, b], ignore_index=True)
test_tbl = test_tbl.sort_values("RMSE_log")
test_tbl.to_csv(os.path.join(OUT, "person_c_model_comparison.csv"), index=False)

# Sensitivity: price-scale metrics are dominated by a handful of >$1M
# listings (Person A flagged them for review). Report them without those rows.
keep = ~test["flag_extreme_price_review"].astype(bool).to_numpy()
sens_tbl = pd.DataFrame([evaluate(n, p[keep], y_test[keep], price_test[keep])
                         for n, p in test_preds.items()]).sort_values("RMSE_log")
sens_tbl.insert(1, "n_test", int(keep.sum()))
sens_tbl.to_csv(os.path.join(OUT, "person_c_model_comparison_excl_extreme_price.csv"),
                index=False)
print(f"[person_c] extreme-price rows dropped for sensitivity table: {(~keep).sum()}")

# ----------------------------------------------------------------------
# 6. Robustness: random KFold vs GroupKFold(brand_model); seen vs unseen
# ----------------------------------------------------------------------
grp_rows = []
gkf = GroupKFold(n_splits=5)
for name in list(baselines) + tree_names:
    for label, splitter, g in [("KFold_random", CV, None),
                               ("GroupKFold_brand_model", gkf, groups_train)]:
        r = cross_validate(clone(fitted[name]), X_train, y_train, cv=splitter,
                           groups=g, scoring=["neg_root_mean_squared_error", "r2"])
        grp_rows.append({"model": name, "validation": label,
                         "RMSE_log": -r["test_neg_root_mean_squared_error"].mean(),
                         "R2_log": r["test_r2"].mean()})
grp_tbl = pd.DataFrame(grp_rows)

seen = test["brand_model"].isin(set(train["brand_model"])).to_numpy()
seen_rows = []
for name in list(baselines) + tree_names:
    for label, mask in [("test_seen_brand_model", seen),
                        ("test_unseen_brand_model", ~seen)]:
        r = evaluate(name, test_preds[name][mask], y_test[mask], price_test[mask])
        seen_rows.append({"model": name, "validation": label,
                          "n": int(mask.sum()), "RMSE_log": r["RMSE_log"],
                          "R2_log": r["R2_log"], "MedAPE_pct": r["MedAPE_pct"]})
grp_tbl = pd.concat([grp_tbl, pd.DataFrame(seen_rows)], ignore_index=True)
grp_tbl.to_csv(os.path.join(OUT, "person_c_group_validation.csv"), index=False)
print(f"[person_c] test rows with brand_model unseen in train: {(~seen).sum()} / {len(seen)}")

# ----------------------------------------------------------------------
# 7. Price ranges: split-conformal prediction intervals
#    Calibration scores come from 5-fold out-of-fold predictions on TRAIN,
#    so the test set is untouched until the final coverage check.
# ----------------------------------------------------------------------
def conformal_q(scores, alpha):
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return np.quantile(scores, level, method="higher")


oof_best = cross_val_predict(clone(best_model), X_train, y_train, cv=CV)
abs_res = np.abs(y_train - oof_best)
pred_best = test_preds[best_name]

# Conformalised quantile regression (CQR) with XGBoost quantile models ->
# interval width adapts to the car (wider for rare / expensive cars).
xgb_params = {k.replace("m__", ""): v for k, v in
              fitted["XGBoost"].get_params().items() if k.startswith("m__")}
xgb_params.update(objective="reg:quantileerror")

interval_rows, interval_store = [], {}
for alpha in (0.20, 0.10):
    cov = 1 - alpha
    # (a) absolute-residual conformal (constant width on the log scale)
    q = conformal_q(abs_res, alpha)
    lo_a, hi_a = pred_best - q, pred_best + q
    # (b) CQR
    qm = {}
    for tag, a in (("lo", alpha / 2), ("hi", 1 - alpha / 2)):
        p = dict(xgb_params, quantile_alpha=a)
        qm[tag] = Pipeline([("pre", make_preprocessor()), ("m", XGBRegressor(**p))])
    oof_lo = cross_val_predict(clone(qm["lo"]), X_train, y_train, cv=CV)
    oof_hi = cross_val_predict(clone(qm["hi"]), X_train, y_train, cv=CV)
    scores = np.maximum(oof_lo - y_train, y_train - oof_hi)
    qc = conformal_q(scores, alpha)
    lo_b = qm["lo"].fit(X_train, y_train).predict(X_test) - qc
    hi_b = qm["hi"].fit(X_train, y_train).predict(X_test) + qc
    lo_b, hi_b = np.minimum(lo_b, pred_best), np.maximum(hi_b, pred_best)
    if alpha == 0.10:
        # The 80% and 90% quantile models are fitted separately, so for a few
        # cars the 80% range poked outside the 90% range. Widen the 90% range
        # to contain the 80% one (this can only raise its coverage).
        lo80_b, hi80_b = cqr_80
        lo_b, hi_b = np.minimum(lo_b, lo80_b), np.maximum(hi_b, hi80_b)
    else:
        cqr_80 = (lo_b, hi_b)

    for method, lo, hi in (("Conformal_abs_residual", lo_a, hi_a),
                           ("Conformal_quantile_XGB", lo_b, hi_b)):
        plo, phi = np.expm1(lo), np.expm1(hi)
        inside = (price_test >= plo) & (price_test <= phi)
        interval_rows.append({
            "method": method, "nominal_coverage": cov,
            "test_coverage": inside.mean(),
            "coverage_unseen_brand_model": inside[~seen].mean(),
            "median_width_USD": np.median(phi - plo),
            "median_relative_width": np.median((phi - plo) / np.expm1(pred_best)),
        })
        interval_store[(method, cov)] = (plo, phi)

int_tbl = pd.DataFrame(interval_rows)
int_tbl.to_csv(os.path.join(OUT, "person_c_prediction_intervals_summary.csv"), index=False)

lo90, hi90 = interval_store[("Conformal_quantile_XGB", 0.9)]
lo80, hi80 = interval_store[("Conformal_quantile_XGB", 0.8)]
pd.DataFrame({
    "record_id": test["record_id"], "brand_model": test["brand_model"],
    "model_year": test["model_year"], "mileage": test["mileage"],
    "price_actual": price_test,
    "price_pred": np.round(np.expm1(pred_best), 0),
    "pi80_low": np.round(lo80, 0), "pi80_high": np.round(hi80, 0),
    "pi90_low": np.round(lo90, 0), "pi90_high": np.round(hi90, 0),
    "brand_model_seen_in_train": seen,
}).to_csv(os.path.join(OUT, "person_c_test_predictions_with_intervals.csv"), index=False)

# ----------------------------------------------------------------------
# 8. Interpretation hand-offs (SHAP itself is Person D's task)
# ----------------------------------------------------------------------
pi = permutation_importance(best_model, X_test, y_test, scoring="r2",
                            n_repeats=5 if FAST else 20, random_state=SEED,
                            n_jobs=1)
imp_tbl = pd.DataFrame({"feature": FEATURES,
                        "importance_drop_R2": pi.importances_mean,
                        "sd": pi.importances_std}
                       ).sort_values("importance_drop_R2", ascending=False)
imp_tbl.to_csv(os.path.join(OUT, "person_c_permutation_importance.csv"), index=False)


def partial_dependence(model, X, feature, grid, extra=None):
    """Average predicted log-price when `feature` is set to each grid value.
    `extra` lets dependent features move together (miles_per_year)."""
    out = []
    for v in grid:
        Xm = X.copy()
        Xm[feature] = v
        if extra:
            extra(Xm)
        out.append(model.predict(Xm).mean())
    return np.array(out)


def _mpy(Xm):
    Xm["miles_per_year"] = Xm["mileage"] / np.maximum(Xm["car_age_proxy"], 1)


age_grid = np.arange(0, 31)
mil_grid = np.linspace(0, 250_000, 51)
pd_age = {n: partial_dependence(fitted[n], X_train, "car_age_proxy", age_grid, _mpy)
          for n in tree_names}
pd_mil = {n: partial_dependence(fitted[n], X_train, "mileage", mil_grid, _mpy)
          for n in tree_names}
pd.DataFrame({"car_age_proxy": age_grid,
              **{f"{n}_pd_log_price": v for n, v in pd_age.items()}}
             ).to_csv(os.path.join(OUT, "person_c_partial_dependence_age.csv"), index=False)
pd.DataFrame({"mileage": mil_grid,
              **{f"{n}_pd_log_price": v for n, v in pd_mil.items()}}
             ).to_csv(os.path.join(OUT, "person_c_partial_dependence_mileage.csv"), index=False)

# Research question 3 (model-based view): predicted price difference if the
# same car were listed with vs without a reported accident, all else equal.
acc_rows = []
for n in tree_names + ["OLS_baseline"]:
    X1, X0 = X_test.copy(), X_test.copy()
    X1["has_reported_accident"], X0["has_reported_accident"] = 1.0, 0.0
    ratio = np.exp(fitted[n].predict(X1) - fitted[n].predict(X0))
    # Spread across cars (heterogeneity), NOT a confidence interval for the
    # effect; formal inference belongs to the OLS model (Person B).
    acc_rows.append({"model": n,
                     "mean_pct_diff_accident_vs_none": 100 * (ratio.mean() - 1),
                     "median_pct_diff": 100 * (np.median(ratio) - 1),
                     "p10_across_cars_pct": 100 * (np.percentile(ratio, 10) - 1),
                     "p90_across_cars_pct": 100 * (np.percentile(ratio, 90) - 1)})
pd.DataFrame(acc_rows).to_csv(os.path.join(OUT, "person_c_accident_effect.csv"), index=False)

# ----------------------------------------------------------------------
# 9. Figures
# ----------------------------------------------------------------------
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False})

# C1: test performance comparison (log RMSE, includes Person B)
t = test_tbl.sort_values("RMSE_log", ascending=False)
fig, ax = plt.subplots(figsize=(7, 4.2))
colors = ["#999999" if m.startswith("PersonB_") else "#2b6cb0" for m in t["model"]]
ax.barh(t["model"], t["RMSE_log"], color=colors)
for yv, v in enumerate(t["RMSE_log"]):
    ax.text(v + 0.003, yv, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlabel("Test RMSE on log-price (lower is better)")
ax.set_title("Person C models (blue) vs Person B models (grey)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_c1_model_comparison.png")); plt.close(fig)

# C2: predicted vs actual with 90% interval, best model
order = np.argsort(price_test)
fig, ax = plt.subplots(figsize=(6, 5.5))
ax.vlines(price_test[order], lo90[order], hi90[order], color="#90cdf4", lw=0.6,
          alpha=0.6, label="90% conformal range")
ax.scatter(price_test, np.expm1(pred_best), s=7, color="#2b6cb0", label=f"{best_name} prediction")
lim = [price_test.min() * 0.8, price_test.max() * 1.2]
ax.plot(lim, lim, "k--", lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Actual listing price (USD, log axis)")
ax.set_ylabel("Predicted price (USD, log axis)")
ax.legend(frameon=False, fontsize=8)
ax.set_title("Test set: point prediction and 90% price range")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_c2_pred_vs_actual_intervals.png")); plt.close(fig)

# C3: permutation importance
it = imp_tbl.iloc[::-1]
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.barh(it["feature"], it["importance_drop_R2"], xerr=it["sd"], color="#2b6cb0")
ax.set_xlabel("Drop in test R² (log price) when the feature is shuffled")
ax.set_title(f"Permutation importance — {best_name}")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_c3_permutation_importance.png")); plt.close(fig)

# C4: partial dependence age & mileage, relative to the curve's value at 0
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for n in tree_names:
    axes[0].plot(age_grid, 100 * np.expm1(pd_age[n] - pd_age[n][0]), label=n)
    axes[1].plot(mil_grid / 1000, 100 * np.expm1(pd_mil[n] - pd_mil[n][0]), label=n)
axes[0].set_xlabel("Car age proxy (years)"); axes[1].set_xlabel("Mileage (thousand miles)")
for a in axes:
    a.set_ylabel("Predicted price vs. new / 0 miles (%)")
    a.axhline(0, color="k", lw=0.5); a.legend(frameon=False, fontsize=8)
axes[0].set_title("Partial dependence: age"); axes[1].set_title("Partial dependence: mileage")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_c4_partial_dependence.png")); plt.close(fig)

# C5: random vs grouped validation
gp = grp_tbl[grp_tbl["validation"].isin(["KFold_random", "GroupKFold_brand_model"])]
gp = gp.pivot(index="model", columns="validation", values="R2_log")
fig, ax = plt.subplots(figsize=(6.5, 4))
x = np.arange(len(gp))
ax.bar(x - 0.2, gp["KFold_random"], 0.4, label="Random 5-fold", color="#2b6cb0")
ax.bar(x + 0.2, gp["GroupKFold_brand_model"], 0.4, label="Grouped by brand_model", color="#ed8936")
ax.set_xticks(x); ax.set_xticklabels(gp.index, rotation=20, ha="right")
ax.set_ylabel("CV R² (log price)"); ax.set_ylim(0.5, 0.9)
ax.legend(frameon=False, fontsize=8)
ax.set_title("How much accuracy depends on having seen the model before")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_c5_group_validation.png")); plt.close(fig)

# ----------------------------------------------------------------------
# 10. Console summary
# ----------------------------------------------------------------------
pd.set_option("display.width", 160, "display.max_columns", 20)
print("\n=== CV tuning (train, 5-fold) ===")
print(cv_tbl[["model", "cv_RMSE_log", "cv_R2_log", "seconds"]].round(4).to_string(index=False))
print("\n=== Test set ===")
print(test_tbl.round(4).to_string(index=False))
print("\n=== Test set without >$1M flagged listings ===")
print(sens_tbl.round(4).to_string(index=False))
print("\n=== Group validation ===")
print(grp_tbl.round(4).to_string(index=False))
print("\n=== Prediction intervals ===")
print(int_tbl.round(3).to_string(index=False))
print("\n=== Accident effect (model-based) ===")
print(pd.DataFrame(acc_rows).round(2).to_string(index=False))
print("\n=== Permutation importance ===")
print(imp_tbl.round(4).to_string(index=False))
print("\n[person_c] done.")
