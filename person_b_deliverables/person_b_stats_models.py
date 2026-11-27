# -*- coding: utf-8 -*-
"""
person_b_stats_models.py
Person B (Stats person): interpretable models for used-car price prediction.

Goal:
  1. "Which factors actually matter?"  -> OLS (with p-values), Lasso (CV),
     GAM and EBM feature importance.
  2. "How does price change with age / mileage?" -> smooth GAM spline curves
     and EBM shape functions, in an easy-to-read plot.

Data contract (from Person A):
  * Use train_clean_unimputed.csv / test_clean_unimputed.csv.
  * Never use record_id, log_price, analysis_included as predictors.
  * All imputation / encoding / scaling is fitted on TRAIN DATA ONLY.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# --- Path setup: use the submitted project folder structure ------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_candidates = [os.path.join(os.path.dirname(_SCRIPT_DIR),
                            "person_a_deliverables")]
DATA = next((p for p in _candidates
             if os.path.exists(os.path.join(p, "train_clean_unimputed.csv"))), None)
if DATA is None:
    raise FileNotFoundError(
        "Could not find person_a_deliverables/train_clean_unimputed.csv "
        "in the project folder.")
OUT = _SCRIPT_DIR   # outputs are written next to this script
os.makedirs(f"{OUT}/figures_b", exist_ok=True)
print(f"[person_b] data directory : {DATA}")
print(f"[person_b] output directory: {OUT}")

# ----------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------
train = pd.read_csv(f"{DATA}/train_clean_unimputed.csv")
test  = pd.read_csv(f"{DATA}/test_clean_unimputed.csv")
train = train[train["analysis_included"]].reset_index(drop=True)
test  = test[test["analysis_included"]].reset_index(drop=True)

y_train = train["log_price"].values
y_test  = test["log_price"].values
price_test = test["price"].values

# ----------------------------------------------------------------------
# 2. Feature engineering (leakage-safe: category lists from TRAIN only)
# ----------------------------------------------------------------------
# fuel_type has 7 levels; keep all of them so every dummy is named after a
# real fuel (top-6 previously relabelled Plug-In Hybrid as "Other").
TOPK = {"brand": 15, "fuel_type": 7, "ext_col": 8, "int_col": 8}
# Top-K category lists are learned from TRAIN only and then applied to test
# (previously each set computed its own list, so test rows were grouped
# differently from training rows).
KEEP = {c: set(train[c].fillna("Unknown").value_counts().index[:k])
        for c, k in TOPK.items()}


def topk(s, col, other="Other"):
    s = s.fillna("Unknown")
    return s.where(s.isin(KEEP[col]), other)

def simplify_transmission(s):
    s = s.fillna("Unknown").str.upper()
    auto = s.str.contains("A/T") | s.str.contains("AUTOMATIC") | s.str.contains("CVT")
    man  = s.str.contains("M/T") | s.str.contains("MANUAL")
    out = np.where(auto, "Automatic", np.where(man, "Manual", "Other/Unknown"))
    return pd.Series(out, index=s.index)

def build_features(df):
    X = pd.DataFrame(index=df.index)
    X["car_age_proxy"]       = df["car_age_proxy"]
    X["mileage"]             = df["mileage"]
    X["horsepower"]          = df["horsepower"]
    X["engine_displacement_l"] = df["engine_displacement_l"]
    X["cylinders"]           = df["cylinders"]
    X["forced_induction"]    = df["forced_induction"].astype(float)
    X["brand"]       = topk(df["brand"], "brand")
    X["fuel_type"]   = topk(df["fuel_type"], "fuel_type")
    X["transmission"]= simplify_transmission(df["transmission"])
    X["accident"]    = df["accident"].fillna("Unknown")
    X["clean_title"] = df["clean_title"].fillna("Unknown")
    X["ext_col"]     = topk(df["ext_col"], "ext_col")
    X["int_col"]     = topk(df["int_col"], "int_col")
    return X

X_train = build_features(train)
X_test  = build_features(test)

NUM = ["car_age_proxy", "mileage", "horsepower", "engine_displacement_l",
       "cylinders", "forced_induction"]
CAT = ["brand", "fuel_type", "transmission", "accident", "clean_title",
       "ext_col", "int_col"]

# ----------------------------------------------------------------------
# 3a. OLS (interpretable linear model, with p-values from statsmodels)
# ----------------------------------------------------------------------
# Each categorical gets an explicit reference level that is DROPPED from the
# design. Without this, full one-hot sets + intercept are perfectly collinear
# (rank 48 of 55 columns before the fix), so dummy coefficients and p-values
# were not identified. Every dummy coefficient now reads "vs. reference".
REFERENCE = {
    "brand": X_train.loc[X_train["brand"] != "Other", "brand"].mode()[0],  # most common named brand
    "fuel_type": "Gasoline",
    "transmission": "Automatic",
    "accident": "None reported",
    "clean_title": "Yes",
    "ext_col": X_train["ext_col"].mode()[0],
    "int_col": X_train["int_col"].mode()[0],
}
print("[person_b] reference levels:", REFERENCE)


def onehot():
    return OneHotEncoder(drop=[REFERENCE[c] for c in CAT],
                         handle_unknown="ignore", sparse_output=False)


dense_pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), NUM),
    ("cat", onehot(), CAT),
])
Ztr = dense_pre.fit_transform(X_train)  # fit on train only
Zte = dense_pre.transform(X_test)
feat_names = [n.split("__", 1)[-1] for n in dense_pre.get_feature_names_out()]
assert np.linalg.matrix_rank(np.column_stack([np.ones(len(Ztr)), Ztr])) == Ztr.shape[1] + 1, \
    "OLS design is rank-deficient"

ols = LinearRegression().fit(Ztr, y_train)
# Heteroskedasticity-robust (HC3) standard errors: residual spread clearly
# differs across price levels, so classical SEs would be too optimistic.
sm_ols = sm.OLS(y_train, sm.add_constant(Ztr)).fit(cov_type="HC3")
ci = sm_ols.conf_int()[1:]

coef_tbl = pd.DataFrame({"feature": feat_names,
                         "coef": ols.coef_,
                         "ci95_low": ci[:, 0], "ci95_high": ci[:, 1],
                         "pct_effect": 100 * np.expm1(ols.coef_),
                         "p_value": sm_ols.pvalues[1:],
                         "significant_5pct": sm_ols.pvalues[1:] < 0.05})
coef_tbl["abs_coef"] = coef_tbl["coef"].abs()
coef_tbl = coef_tbl.sort_values("abs_coef", ascending=False)
coef_tbl.to_csv(f"{OUT}/person_b_ols_coefficients.csv", index=False)

# Multicollinearity diagnostics for the linear specification (proposal):
# variance inflation factor of every design column, computed with the
# intercept included. VIF > 5 deserves a caution, > 10 is serious.
_Zc = sm.add_constant(Ztr)
vif_tbl = pd.DataFrame({
    "feature": feat_names,
    "VIF": [variance_inflation_factor(_Zc, j + 1) for j in range(Ztr.shape[1])],
})
vif_tbl["type"] = np.where(vif_tbl["feature"].isin(NUM), "numeric", "dummy")
vif_tbl = vif_tbl.sort_values("VIF", ascending=False)
vif_tbl.to_csv(f"{OUT}/person_b_vif.csv", index=False)
print("[person_b] VIF (numeric features):")
print(vif_tbl[vif_tbl["type"] == "numeric"].round(2).to_string(index=False))
print("[person_b] largest dummy VIFs:")
print(vif_tbl[vif_tbl["type"] == "dummy"].head(5).round(2).to_string(index=False))

# ----------------------------------------------------------------------
# 3b. Lasso (CV) on the same design -> sparse "what matters" list
# ----------------------------------------------------------------------
# Default alpha grid (100 values) — works on every scikit-learn version;
# `alphas=100` as an integer is only accepted from scikit-learn 1.7.
lasso = LassoCV(cv=KFold(5, shuffle=True, random_state=42),
                random_state=42, max_iter=20000).fit(Ztr, y_train)
lasso_tbl = pd.DataFrame({"feature": feat_names,
                          "coef": lasso.coef_})
lasso_tbl = lasso_tbl[lasso_tbl["coef"] != 0].sort_values("coef", key=abs,
                                                          ascending=False)
lasso_tbl.to_csv(f"{OUT}/person_b_lasso_nonzero_coefficients.csv", index=False)

# ----------------------------------------------------------------------
# 3c. GAM: linear model on cubic B-spline bases + dummies
# ----------------------------------------------------------------------
gam_pre = ColumnTransformer([
    ("age",  Pipeline([("imp", SimpleImputer(strategy="median")),
                       ("spl", SplineTransformer(n_knots=6, degree=3, include_bias=False))]),
     ["car_age_proxy"]),
    ("mil",  Pipeline([("imp", SimpleImputer(strategy="median")),
                       ("spl", SplineTransformer(n_knots=8, degree=3, include_bias=False))]),
     ["mileage"]),
    ("num",  Pipeline([("imp", SimpleImputer(strategy="median")),
                       ("sc", StandardScaler())]),
     ["horsepower", "engine_displacement_l", "cylinders", "forced_induction"]),
    ("cat",  onehot(), CAT),
])
Gtr = gam_pre.fit_transform(X_train)
Gte = gam_pre.transform(X_test)
gam = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(Gtr, y_train)

# ----------------------------------------------------------------------
# 3d. EBM-style model: binned main-effect boosting (GA2M main effects only)
# ----------------------------------------------------------------------
class EBMMainEffects:
    """Simplified Explainable Boosting Machine (main effects only).

    Each feature is binned (quantile bins for numeric, top-K levels for
    categorical). Cyclic gradient boosting where each weak learner is a
    per-bin constant -> the learned per-bin values ARE the shape functions,
    so the model stays fully additive and readable.
    """
    def __init__(self, n_bins=20, top_k=10, learning_rate=0.1, n_rounds=120):
        self.n_bins, self.top_k = n_bins, top_k
        self.lr, self.n_rounds = learning_rate, n_rounds

    def _encode_fit(self, X):
        self.maps_, self.n_levels_ = {}, {}
        for c in X.columns:
            if c in NUM:
                uniq = np.unique(X[c].dropna())
                if len(uniq) <= self.n_bins:
                    # Few distinct values (binary forced_induction, cylinder
                    # counts): one bin per value. Quantile bins previously
                    # merged 0 and 1 of forced_induction into a single bin,
                    # so the EBM could not learn it at all.
                    bins = np.concatenate([[-np.inf], (uniq[:-1] + uniq[1:]) / 2, [np.inf]])
                else:
                    _, bins = pd.qcut(X[c], q=self.n_bins, retbins=True,
                                      duplicates="drop")
                    bins[0], bins[-1] = -np.inf, np.inf
                self.maps_[c] = ("num", bins)
                # one extra bin at the end for missing values (previously
                # np.digitize sent NaN into the TOP bin, e.g. 20% of cars
                # with unknown horsepower were treated as the most powerful)
                self.n_levels_[c] = len(bins) - 1 + 1
            else:
                vc = X[c].value_counts()
                keep = list(vc.index[: self.top_k])
                mapping = {v: i for i, v in enumerate(keep)}
                self.maps_[c] = ("cat", mapping)
                self.n_levels_[c] = len(keep) + 1      # +1 for Other

    def _encode_transform(self, X):
        cols = []
        for c in X.columns:
            kind, mp = self.maps_[c]
            if kind == "num":
                v = X[c].to_numpy(dtype=float)
                miss_bin = self.n_levels_[c] - 1
                idx = np.clip(np.digitize(v, mp) - 1, 0, miss_bin - 1)
                idx[np.isnan(v)] = miss_bin
                cols.append(idx.astype(int))
            else:
                cols.append(X[c].map(mp).fillna(self.n_levels_[c] - 1).astype(int))
        return np.column_stack(cols)

    def fit(self, X, y):
        self._encode_fit(X)
        B = self._encode_transform(X)
        self.cols_ = list(X.columns)
        self.base_ = y.mean()
        shapes = {c: np.zeros(self.n_levels_[c]) for c in self.cols_}
        resid = y - self.base_
        for _ in range(self.n_rounds):
            for j, c in enumerate(self.cols_):
                cnt = np.bincount(B[:, j], minlength=self.n_levels_[c])
                s = np.bincount(B[:, j], weights=resid, minlength=self.n_levels_[c])
                update = np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0)
                update -= (update * cnt).sum() / cnt.sum()      # centering
                shapes[c] += self.lr * update
                resid -= self.lr * update[B[:, j]]
        self.shapes_ = shapes
        # feature importance = mean |contribution| over training rows
        self.importance_ = {c: np.abs(shapes[c][B[:, j]]).mean()
                            for j, c in enumerate(self.cols_)}
        return self

    def predict(self, X):
        B = self._encode_transform(X)
        pred = np.full(len(X), self.base_)
        for j, c in enumerate(self.cols_):
            pred += self.shapes_[c][B[:, j]]
        return pred

ebm = EBMMainEffects().fit(X_train, y_train)

# ----------------------------------------------------------------------
# 4. Model comparison (test set)
# ----------------------------------------------------------------------
# Metrics on the log scale AND on the original USD scale (proposal requires
# USD). The >$1M flagged listing (Bugatti Veyron, test set) dominates USD
# squared error, so USD metrics are also given without it.
not_extreme = ~test["flag_extreme_price_review"].astype(bool).to_numpy()

rows = []
for name, model, Xt in [
    ("OLS_linear", ols, Zte),
    ("Lasso_CV",   lasso, Zte),
    ("GAM_splines", gam, Gte),
    ("EBM_main_effects", ebm, X_test),
]:
    yh_log = model.predict(Xt)
    pred_price = np.expm1(yh_log)
    ape = np.abs(pred_price - price_test) / price_test
    k = not_extreme
    rows.append({
        "model": name,
        "R2_log_price": r2_score(y_test, yh_log),
        "RMSE_log": np.sqrt(mean_squared_error(y_test, yh_log)),
        "MAE_log": mean_absolute_error(y_test, yh_log),
        "R2_price": r2_score(price_test, pred_price),
        "RMSE_price_USD": np.sqrt(mean_squared_error(price_test, pred_price)),
        "MAE_price_USD": mean_absolute_error(price_test, pred_price),
        "MedAPE_pct": 100 * np.median(ape),
        "R2_price_excl_extreme": r2_score(price_test[k], pred_price[k]),
        "RMSE_price_USD_excl_extreme": np.sqrt(mean_squared_error(price_test[k], pred_price[k])),
        "MAE_price_USD_excl_extreme": mean_absolute_error(price_test[k], pred_price[k]),
    })
comp = pd.DataFrame(rows)
comp.to_csv(f"{OUT}/person_b_model_comparison.csv", index=False)
print(comp.round(4).to_string(index=False))

# Research question 3: conditional price difference for a reported accident
# (vs "None reported"), all other observed characteristics held fixed.
acc = coef_tbl[coef_tbl["feature"].str.startswith("accident_")].copy()
for col in ["coef", "ci95_low", "ci95_high"]:
    acc[col.replace("coef", "pct").replace("ci95", "pct_ci95")] = 100 * np.expm1(acc[col])
acc.to_csv(f"{OUT}/person_b_accident_effect.csv", index=False)
print("\n[person_b] accident effect vs 'None reported' (OLS, HC3 95% CI):")
print(acc[["feature", "pct", "pct_ci95_low", "pct_ci95_high", "p_value"]].round(3).to_string(index=False))

# ----------------------------------------------------------------------
# 5. Feature importance summary ("which factors actually matter")
# ----------------------------------------------------------------------
imp = pd.DataFrame({
    "feature": list(ebm.importance_.keys()),
    "EBM_importance": list(ebm.importance_.values()),
})
imp["GAM_range_log"] = np.nan
imp = imp.sort_values("EBM_importance", ascending=False)
imp.to_csv(f"{OUT}/person_b_feature_importance_ebm.csv", index=False)

# ----------------------------------------------------------------------
# 6. Partial-dependence style shape curves for age & mileage (GAM + EBM)
# ----------------------------------------------------------------------
def gam_shape(feature, grid):
    """GAM partial dependence: hold other features fixed, vary one."""
    preds = []
    Xg = X_test.copy()
    for g in grid:
        Xg[feature] = g
        preds.append(gam_pre.transform(Xg) @ gam.coef_ + gam.intercept_)
    return np.array(preds).mean(axis=1)

def ebm_shape(feature, grid):
    """EBM shape function on a grid (exact, additive model)."""
    kind, mp = ebm.maps_[feature]
    if kind == "num":   # last level is the missing-value bin, never on the grid
        idx = np.clip(np.digitize(grid, mp) - 1, 0, ebm.n_levels_[feature] - 2)
    else:
        idx = pd.Series(grid).map(mp).fillna(ebm.n_levels_[feature] - 1).astype(int).values
    return ebm.shapes_[feature][idx]

def plot_shape(feature, grid, xlab, fname, xscale=None):
    gam_y = gam_shape(feature, grid) - gam_shape(feature, [np.median(grid)])[0]
    ebm_y = ebm_shape(feature, grid) - ebm_shape(feature, [np.median(grid)])[0]
    ref_price = np.median(price_test)   # median: the mean is inflated by >$1M cars
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(grid, gam_y, lw=2.5, label="GAM (spline)", color="#1f77b4")
    ax.plot(grid, ebm_y, lw=2.5, ls="--", label="EBM (binned)", color="#ff7f0e")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel(xlab); ax.set_ylabel("effect on log(price)")
    ax.set_title(f"How {xlab.lower()} changes predicted price")
    ax2 = ax.twinx()
    ax2.set_ylim([ref_price * (np.exp(ax.get_ylim()[0]) - 1),
                  ref_price * (np.exp(ax.get_ylim()[1]) - 1)])
    ax2.set_ylabel("≈ USD change (at median test price)")
    ax.legend(); fig.tight_layout()
    fig.savefig(f"{OUT}/figures_b/{fname}", dpi=150); plt.close(fig)

age_grid = np.linspace(0, 25, 60)
mil_grid = np.linspace(0, 250000, 80)
plot_shape("car_age_proxy", age_grid, "Car age (years, proxy)", "fig_b1_age_curve.png")
plot_shape("mileage", mil_grid, "Mileage (miles)", "fig_b2_mileage_curve.png")

# Age and mileage are strongly correlated, so the age curve above is an
# effect AT FIXED MILEAGE (a 1-year-old car with 60k miles is unusual and
# cheap). For "how a typical car loses value", move both together:
# mileage = age x median training miles-per-year.
mpy = float(np.nanmedian(train["miles_per_year"]))
typ_age = np.arange(0, 21)


def typical_curve_gam():
    out = []
    for a in typ_age:
        Xg = X_test.copy()
        Xg["car_age_proxy"], Xg["mileage"] = a, a * mpy
        out.append((gam_pre.transform(Xg) @ gam.coef_ + gam.intercept_).mean())
    return np.array(out)


def typical_curve_ebm():
    return (ebm_shape("car_age_proxy", typ_age.astype(float))
            + ebm_shape("mileage", typ_age * mpy))


typ = pd.DataFrame({"car_age_proxy": typ_age, "mileage": typ_age * mpy,
                    "GAM_pct_vs_new": 100 * np.expm1(typical_curve_gam() - typical_curve_gam()[0]),
                    "EBM_pct_vs_new": 100 * np.expm1(typical_curve_ebm() - typical_curve_ebm()[0])})
typ.to_csv(f"{OUT}/person_b_typical_depreciation.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(typ_age, typ["GAM_pct_vs_new"], lw=2.5, label="GAM (spline)", color="#1f77b4")
ax.plot(typ_age, typ["EBM_pct_vs_new"], lw=2.5, ls="--", label="EBM (binned)", color="#ff7f0e")
ax.axhline(0, color="grey", lw=0.8)
ax.set_xlabel(f"Car age (years), with mileage growing {mpy:,.0f} miles/year")
ax.set_ylabel("Predicted price vs. a new car (%)")
ax.set_title("Typical-use depreciation: age and mileage moving together")
ax.legend(); fig.tight_layout()
fig.savefig(f"{OUT}/figures_b/fig_b6_typical_depreciation.png", dpi=150); plt.close(fig)
print("[person_b] typical-use depreciation (% vs new):")
print(typ.iloc[[1, 3, 5, 8, 10, 15, 20]].round(1).to_string(index=False))

# ----------------------------------------------------------------------
# 7. Figures: coefficients
# ----------------------------------------------------------------------
sig = coef_tbl[coef_tbl["significant_5pct"]].head(20)
fig, ax = plt.subplots(figsize=(8, 6))
colors = ["#2ca02c" if v > 0 else "#d62728" for v in sig["coef"]]
ax.barh(sig["feature"][::-1], sig["coef"][::-1], color=colors[::-1])
ax.set_title("OLS: top-20 significant effects on log(price)")
ax.set_xlabel("coefficient: numeric = per 1 SD; category = vs. reference level")
fig.tight_layout(); fig.savefig(f"{OUT}/figures_b/fig_b3_ols_top_coefs.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 6))
ls = lasso_tbl.head(20)
colors = ["#2ca02c" if v > 0 else "#d62728" for v in ls["coef"]]
ax.barh(ls["feature"][::-1], ls["coef"][::-1], color=colors[::-1])
ax.set_title(f"Lasso (CV, alpha={lasso.alpha_:.4f}): top-20 non-zero effects")
ax.set_xlabel("coefficient: numeric = per 1 SD; category = vs. reference level")
fig.tight_layout(); fig.savefig(f"{OUT}/figures_b/fig_b4_lasso_top_coefs.png", dpi=150)
plt.close(fig)

# prediction vs actual for all models
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, (name, model, Xt) in zip(axes, [
        ("OLS_linear", ols, Zte), ("Lasso_CV", lasso, Zte),
        ("GAM_splines", gam, Gte), ("EBM_main_effects", ebm, X_test)]):
    yh = model.predict(Xt)
    ax.scatter(y_test, yh, s=5, alpha=0.3)
    lim = [y_test.min(), y_test.max()]
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_title(name); ax.set_xlabel("actual log price"); ax.set_ylabel("predicted")
fig.tight_layout(); fig.savefig(f"{OUT}/figures_b/fig_b5_pred_vs_actual.png", dpi=150)
plt.close(fig)

print("Person B pipeline finished. Outputs written to", OUT)
