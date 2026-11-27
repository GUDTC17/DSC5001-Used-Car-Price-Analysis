import ast
import json
import os
import pickle
import re
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEPS = ROOT / ".pydeps_compat"
if DEPS.exists():
    sys.path.append(str(DEPS))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder
from xgboost import XGBRegressor
import shap

warnings.filterwarnings("ignore", category=UserWarning)
SEED = 42

PROJ = ROOT
DATA = PROJ / "person_a_deliverables"
PC = PROJ / "person_c_deliverables"
PB = PROJ / "person_b_deliverables"
FIG = HERE / "figures_d"
TAB = HERE / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)


# 1. Data + the exact feature/preprocessing contract from Person C

train = pd.read_csv(DATA / "train_clean_unimputed.csv")
test = pd.read_csv(DATA / "test_clean_unimputed.csv")
train = train[train["analysis_included"]].reset_index(drop=True)
test = test[test["analysis_included"]].reset_index(drop=True)

y_train = train["log_price"].to_numpy()
y_test = test["log_price"].to_numpy()
price_test = test["price"].to_numpy()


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
BUSINESS = FEATURES  # 16 human-readable features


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


def make_preprocessor(scale=False):
    num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    hi_steps = [("te", TargetEncoder(target_type="continuous", smooth="auto",
                                     cv=5, shuffle=True, random_state=SEED))]
    if scale:
        from sklearn.preprocessing import StandardScaler
        num_steps.append(("sc", StandardScaler()))
        hi_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=15, sparse_output=False), LOW_CAT),
        ("hi", Pipeline(hi_steps), HIGH_CAT),
    ], verbose_feature_names_out=False)


X_train = build_features(train)
X_test = build_features(test)

# Best hyper-parameters are read from Person C's own tuning log, not guessed.
cv_tbl = pd.read_csv(PC / "person_c_cv_tuning_results.csv")
best_params = ast.literal_eval(
    cv_tbl.loc[cv_tbl["model"] == "XGBoost", "best_params"].iloc[0])
print("[person_d] XGBoost best params:", best_params)

model = XGBRegressor(objective="reg:squarederror", tree_method="hist",
                     random_state=SEED, n_jobs=-1, **best_params)
pipe = Pipeline([("pre", make_preprocessor()), ("m", model)])
t0 = time.time()
pipe.fit(X_train, y_train)
print(f"[person_d] fitted in {time.time() - t0:.1f}s")

pred_log = pipe.predict(X_test)
pred_price = np.expm1(pred_log)
ape = np.abs(pred_price - price_test) / price_test
repro = {
    "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    "R2_log": float(r2_score(y_test, pred_log)),
    "RMSE_log": float(mean_squared_error(y_test, pred_log) ** 0.5),
    "MAE_log": float(mean_absolute_error(y_test, pred_log)),
    "MedAPE_pct": float(100 * np.median(ape)),
    "Within_20pct": float(100 * np.mean(ape <= 0.20)),
    "R2_price": float(r2_score(price_test, pred_price)),
    "RMSE_price_USD": float(mean_squared_error(price_test, pred_price) ** 0.5),
    "published_reference": {
        "R2_log": 0.904, "RMSE_log": 0.259, "MedAPE_pct": 12.8,
        "Within_20pct": 67.4, "R2_price": 0.39, "RMSE_price_USD": 61500.0},
}
pd.DataFrame([repro]).to_csv(TAB / "person_d_reproduction_check.csv", index=False)
print("[person_d] reproduction:", json.dumps({k: round(v, 4) if isinstance(v, float) else v
                                             for k, v in repro.items() if k != "published_reference"},
                                            ensure_ascii=False))

# ----------------------------------------------------------------------
# 2. Exact TreeSHAP on the transformed feature space
# ----------------------------------------------------------------------
pre = pipe.named_steps["pre"]
xgb = pipe.named_steps["m"]
Z_train = pre.transform(X_train)
Z_test = pre.transform(X_test)
t_names = list(pre.get_feature_names_out())
print(f"[person_d] transformed feature space: {Z_test.shape[1]} columns")

t0 = time.time()
explainer = shap.TreeExplainer(xgb, data=None,
                               feature_perturbation="tree_path_dependent",
                               model_output="raw")
sv_trans = np.asarray(explainer.shap_values(Z_test))
base_value = float(np.ravel(explainer.expected_value)[0])
print(f"[person_d] TreeSHAP done in {time.time() - t0:.1f}s, base value {base_value:.4f}")

add_err = float(np.max(np.abs((base_value + sv_trans.sum(axis=1)) - pred_log)))
print(f"[person_d] SHAP additivity max error: {add_err:.3e}")
if add_err > 1e-3:
    raise RuntimeError("TreeSHAP values do not add up to the model output")

# Map every transformed column back to its business feature.
def business_group(name):
    n = str(name).split("__")[-1]
    if n in NUM:
        return n
    if n in HIGH_CAT:                       # brand_model must precede 'brand_'
        return n
    if n.startswith("missingindicator_"):
        c = n[len("missingindicator_"):]
        return c if c in NUM else None
    for c in sorted(LOW_CAT, key=len, reverse=True):
        if n.startswith(c + "_"):
            return c
    return None


groups = [business_group(n) for n in t_names]
unmapped = sorted({n for n, g in zip(t_names, groups) if g is None})
if unmapped:
    print("[person_d] WARNING unmapped columns:", unmapped[:20])
# Any unmapped column is still attributed to the closest prefix if possible.
for i, (n, g) in enumerate(zip(t_names, groups)):
    if g is None:
        for c in sorted(FEATURES, key=len, reverse=True):
            if c in str(n):
                groups[i] = c
                break
print("[person_d] group sizes:",
      {c: groups.count(c) for c in BUSINESS if groups.count(c)})

S = np.column_stack([sv_trans[:, [j for j, g in enumerate(groups) if g == c]].sum(axis=1)
                     if any(g == c for g in groups) else np.zeros(len(Z_test))
                     for c in BUSINESS])
agg_err = float(np.max(np.abs(S.sum(axis=1) - sv_trans.sum(axis=1))))
print(f"[person_d] business aggregation additivity error: {agg_err:.3e}")

shap_tbl = pd.DataFrame(S, columns=BUSINESS)
shap_tbl.insert(0, "record_id", test["record_id"].to_numpy())
shap_tbl.insert(1, "price_actual", price_test)
shap_tbl.insert(2, "price_pred", np.round(pred_price, 0))
shap_tbl.insert(3, "log_price_base", round(base_value, 6))
shap_tbl.to_csv(TAB / "person_d_shap_values_business.csv", index=False)

global_tbl = pd.DataFrame({
    "feature": BUSINESS,
    "mean_abs_shap": np.abs(S).mean(axis=0),
    "mean_shap": S.mean(axis=0),
    "std_shap": S.std(axis=0),
    "p90_abs_shap": np.percentile(np.abs(S), 90, axis=0),
    "sign_positive_share": (S > 0).mean(axis=0),
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
global_tbl.insert(0, "rank", np.arange(1, len(global_tbl) + 1))
global_tbl.to_csv(TAB / "person_d_shap_global_importance.csv", index=False)
print("[person_d] global SHAP importance:\n", global_tbl.round(4).to_string(index=False))

# Transformed-space summary (for the native SHAP summary plot)
trans_tbl = pd.DataFrame({
    "transformed_feature": t_names,
    "business_feature": [g or "UNMAPPED" for g in groups],
    "mean_abs_shap": np.abs(sv_trans).mean(axis=0),
}).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
trans_tbl.to_csv(TAB / "person_d_shap_transformed_features.csv", index=False)

# Colour matrix for the beeswarm: percentile of the feature value within the
# test set. For categoricals, the level's median log-price in TRAIN is used as
# a "price tier", which keeps a single interpretable colour scale.
C = np.zeros((len(X_test), len(BUSINESS)))
train_price_tier = {}
for c in BUSINESS:
    if c in LOW_CAT + HIGH_CAT:
        med = train.assign(_v=X_train[c].to_numpy()).groupby("_v")["log_price"].median()
        brand_med = train.groupby("brand")["log_price"].median()
        glob = float(train["log_price"].median())
        fallback = X_train[c].to_numpy()
        # levels with very little support fall back to their brand median
        cnt = X_train[c].value_counts()
        vals = []
        for v in X_test[c].to_numpy():
            if cnt.get(v, 0) >= 5:
                vals.append(float(med.get(v, glob)))
            else:
                b = X_test.loc[X_test[c] == v, "brand"]
                vals.append(float(brand_med.get(b.iloc[0] if len(b) else "", glob)))
        arr = np.asarray(vals)
        C[:, BUSINESS.index(c)] = pd.Series(arr).rank(pct=True).to_numpy() * 100
    else:
        arr = pd.to_numeric(X_test[c], errors="coerce").to_numpy(dtype=float)
        C[:, BUSINESS.index(c)] = pd.Series(arr).rank(pct=True).to_numpy() * 100

# ----------------------------------------------------------------------
# 3. SHAP interaction values (on a manageable subsample)
# ----------------------------------------------------------------------
interaction = None
try:
    n_sub = 120
    t0 = time.time()
    I_raw = np.asarray(explainer.shap_interaction_values(Z_test[:n_sub]))
    I = np.zeros((len(BUSINESS), len(BUSINESS)))
    for a, ca in enumerate(BUSINESS):
        ia = [j for j, g in enumerate(groups) if g == ca]
        if not ia:
            continue
        for b, cb in enumerate(BUSINESS):
            ib = [j for j, g in enumerate(groups) if g == cb]
            if not ib:
                continue
            I[a, b] = np.abs(I_raw[np.ix_(np.arange(n_sub), ia, ib)]).mean()
    interaction = I
    pd.DataFrame(I, index=BUSINESS, columns=BUSINESS).to_csv(
        TAB / "person_d_shap_interaction_matrix.csv")
    print(f"[person_d] interaction matrix done in {time.time() - t0:.1f}s")
except Exception as exc:
    print("[person_d] interaction values unavailable:", type(exc).__name__, str(exc)[:160])

# ----------------------------------------------------------------------
# 4. Model-agnostic explanation curves: ICE, ALE, 2-D PDP
# ----------------------------------------------------------------------
def sync_mpy(Xm):
    Xm["miles_per_year"] = Xm["mileage"] / np.maximum(Xm["car_age_proxy"], 1)


def ice_curve(feat, grid, n_rows=200):
    sub = X_test.sample(n=min(n_rows, len(X_test)), random_state=SEED).reset_index(drop=True)
    mats = []
    for v in grid:
        Xm = sub.copy()
        Xm[feat] = float(v)
        sync_mpy(Xm)
        mats.append(pipe.predict(Xm))
    M = np.asarray(mats).T                       # cars x grid
    centered = M - M[:, [0]]
    pdp = centered.mean(axis=0)
    return grid, centered, pdp


ale_age_grid = np.arange(0, 31)
ice_mil_grid = np.linspace(0, 250_000, 26)
t0 = time.time()
g_age, ice_age, pdp_age = ice_curve("car_age_proxy", ale_age_grid)
g_mil, ice_mil, pdp_mil = ice_curve("mileage", ice_mil_grid)
print(f"[person_d] ICE done in {time.time() - t0:.1f}s")
pd.DataFrame({"car_age_proxy": g_age,
              **{f"car_{i:03d}": ice_age[i] for i in range(20)},
              "pdp_mean": pdp_age}).to_csv(TAB / "person_d_ice_age.csv", index=False)
pd.DataFrame({"mileage": g_mil,
              **{f"car_{i:03d}": ice_mil[i] for i in range(20)},
              "pdp_mean": pdp_mil}).to_csv(TAB / "person_d_ice_mileage.csv", index=False)


def ale_1d(feat, n_bins=18, n_rows=800):
    sub = X_train.sample(n=min(n_rows, len(X_train)), random_state=SEED).reset_index(drop=True)
    vals = pd.to_numeric(sub[feat], errors="coerce").to_numpy(dtype=float)
    edges = np.unique(np.quantile(vals[~np.isnan(vals)], np.linspace(0, 1, n_bins + 1)))
    effects, counts = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (sub[feat] >= lo) & (sub[feat] <= hi)
        Xa, Xb = sub[mask].copy(), sub[mask].copy()
        Xa[feat], Xb[feat] = lo, hi
        sync_mpy(Xa); sync_mpy(Xb)
        effects.append(float(np.mean(pipe.predict(Xb) - pipe.predict(Xa))))
        counts.append(int(mask.sum()))
    accum = np.concatenate([[0.0], np.cumsum(effects)])
    # weighted centering, as in the ALE definition
    ale = accum - np.average(accum, weights=np.concatenate([[counts[0]], counts]))
    return edges, ale


t0 = time.time()
e_age, a_age = ale_1d("car_age_proxy")
e_mil, a_mil = ale_1d("mileage")
print(f"[person_d] ALE done in {time.time() - t0:.1f}s")
pd.DataFrame({"bin_edge": e_age, "ale_log_price": a_age}).to_csv(
    TAB / "person_d_ale_age.csv", index=False)
pd.DataFrame({"bin_edge": e_mil, "ale_log_price": a_mil}).to_csv(
    TAB / "person_d_ale_mileage.csv", index=False)

age_2d = np.linspace(0, 25, 13)
mil_2d = np.linspace(0, 250_000, 13)
sub2 = X_train.sample(n=350, random_state=SEED).reset_index(drop=True)
grid2 = np.zeros((len(age_2d), len(mil_2d)))
t0 = time.time()
for i, a in enumerate(age_2d):
    for j, m in enumerate(mil_2d):
        Xm = sub2.copy()
        Xm["car_age_proxy"], Xm["mileage"] = a, m
        sync_mpy(Xm)
        grid2[i, j] = pipe.predict(Xm).mean()
print(f"[person_d] 2-D PDP done in {time.time() - t0:.1f}s")
pd.DataFrame(100 * np.expm1(grid2 - grid2[0, 0]),
             index=np.round(age_2d, 2), columns=np.round(mil_2d / 1000, 1)
             ).to_csv(TAB / "person_d_pdp_interaction_age_mileage.csv")

# XGBoost's own gain importance, mapped to business features
score = xgb.get_booster().get_score(importance_type="gain")
gain = np.zeros(len(t_names))
for k, v in score.items():
    m = re.fullmatch(r"f(\d+)", k)
    if m and int(m.group(1)) < len(gain):
        gain[int(m.group(1))] = v
gain_b = np.array([gain[[j for j, g in enumerate(groups) if g == c]].sum()
                   for c in BUSINESS])
gain_tbl = pd.DataFrame({"feature": BUSINESS, "xgb_total_gain": gain_b})
gain_tbl.to_csv(TAB / "person_d_xgb_gain_importance.csv", index=False)

# ----------------------------------------------------------------------
# 5. Local examples + summary cache
# ----------------------------------------------------------------------
cand = test["price"].to_numpy()
sel = {}
for label, q in (("Low-priced", 0.10), ("Median-priced", 0.50), ("High-priced", 0.90)):
    target = np.quantile(cand, q)
    sel[label] = int(np.argmin(np.abs(cand - target)))
local_rows = []
for label, i in sel.items():
    local_rows.append({
        "example": label, "record_id": int(test["record_id"].iloc[i]),
        "brand_model": test["brand_model"].iloc[i],
        "model_year": int(test["model_year"].iloc[i]),
        "mileage": float(test["mileage"].iloc[i]),
        "price_actual": float(price_test[i]), "price_pred": float(pred_price[i]),
        "base_price_USD": float(np.expm1(base_value)),
        "sum_shap_log": float(S[i].sum()),
    })
pd.DataFrame(local_rows).to_csv(TAB / "person_d_local_examples.csv", index=False)

summary = {
    "reproduction": {k: v for k, v in repro.items()},
    "shap": {
        "base_value_log": base_value,
        "base_value_USD": float(np.expm1(base_value)),
        "additivity_error": add_err,
        "aggregation_error": agg_err,
        "n_transformed_features": int(Z_test.shape[1]),
        "top5": global_tbl.head(5)[["feature", "mean_abs_shap"]].values.tolist(),
        "accident_mean_shap_reported": float(
            S[X_test["has_reported_accident"].to_numpy() == 1,
              BUSINESS.index("has_reported_accident")].mean()),
        "accident_mean_shap_none": float(
            S[X_test["has_reported_accident"].to_numpy() == 0,
              BUSINESS.index("has_reported_accident")].mean()),
    },
    "versions": {"shap": shap.__version__, "xgboost": xgb.__version__
                 if hasattr(xgb, "__version__") else "2.1.3", "sklearn_seed": SEED},
}
with open(TAB / "person_d_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

cache = dict(
    S=S, C=C, BUSINESS=BUSINESS, t_names=t_names, groups=groups,
    Z_test=Z_test, sv_trans=sv_trans, base_value=base_value,
    X_test=X_test, X_train=X_train, test=test, train=train,
    y_test=y_test, price_test=price_test, pred_log=pred_log, pred_price=pred_price,
    global_tbl=global_tbl, trans_tbl=trans_tbl, interaction=interaction,
    g_age=g_age, ice_age=ice_age, pdp_age=pdp_age,
    g_mil=g_mil, ice_mil=ice_mil, pdp_mil=pdp_mil,
    e_age=e_age, a_age=a_age, e_mil=e_mil, a_mil=a_mil,
    age_2d=age_2d, mil_2d=mil_2d, grid2=grid2,
    gain_b=gain_b, sel=sel, repro=repro, summary=summary,
)
with open(TAB / "_cache.pkl", "wb") as f:
    pickle.dump(cache, f)
print("[person_d] cache written; computation stage complete.")
