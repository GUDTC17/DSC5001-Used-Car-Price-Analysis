import json
import pickle
import sys
import textwrap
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
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import spearmanr

PROJ = ROOT
PC = PROJ / "person_c_deliverables"
PB = PROJ / "person_b_deliverables"
FIG = HERE / "figures_d"
TAB = HERE / "tables"
FIG.mkdir(exist_ok=True)

with open(TAB / "_cache.pkl", "rb") as f:
    d = pickle.load(f)
S, C, BUSINESS = d["S"], d["C"], d["BUSINESS"]
X_test, X_train, test, train = d["X_test"], d["X_train"], d["test"], d["train"]
y_test, price_test = d["y_test"], d["price_test"]
pred_log, pred_price = d["pred_log"], d["pred_price"]
base_value = d["base_value"]
global_tbl = d["global_tbl"]

BLUE = "#1E4FA8"
LIGHT = "#5B8FD9"
RED = "#C53030"
GREY = "#4A5568"
GRID = "#E2E8F0"
PALE = "#F0F5FC"

plt.rcParams.update({
    "figure.dpi": 140, "savefig.dpi": 170, "figure.facecolor": "white",
    "axes.facecolor": "white", "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 12.5,
    "axes.titleweight": "bold", "axes.labelsize": 10,
    "font.size": 9, "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "axes.edgecolor": "#8895A7", "xtick.color": GREY, "ytick.color": GREY,
})

META = []


def save(fig, code, title, note, group, rect=None):
    fig.patch.set_facecolor("white")
    ft = getattr(fig, "_pd_footnote", None)
    if ft:
        nlines = ft.count("\n") + 1
        fig.text(0.006, 0.004, ft, fontsize=7.6, color="#718096",
                 va="bottom", ha="left", linespacing=1.4)
        rect = rect or [0, 0.035 + 0.016 * nlines, 1, 0.99]
    try:
        fig.tight_layout(rect=rect) if rect is not None else fig.tight_layout()
    except Exception:
        pass
    path = FIG / f"{code}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    META.append({"code": code, "file": f"figures_d/{code}.png",
                 "title": title, "note": note, "group": group})
    print("[person_d] wrote", path.name)


def footnote(ax, text):
    """Figure-level, wrapped note: tight_layout ignores it, so axes keep full width."""
    ax.figure._pd_footnote = "\n".join(textwrap.wrap(text, width=150))


def pct_axis(ax):
    sec = ax.secondary_yaxis(
        "right", functions=(lambda v: 100 * np.expm1(v),
                            lambda w: np.log1p(np.clip(np.asarray(w) / 100.0,
                                                       -0.999, None))))
    sec.set_ylabel("Approx. price effect (%)", fontsize=9, color=GREY)
    return sec


# ----------------------------------------------------------------------
# D01 - native SHAP summary on the transformed feature space
# ----------------------------------------------------------------------
try:
    import shap
    shap.summary_plot(d["sv_trans"], features=d["Z_test"],
                      feature_names=d["t_names"], max_display=20,
                      show=False, plot_size=(9.2, 7.0))
    fig = plt.gcf()
    fig.set_facecolor("white")
    fig.savefig(FIG / "D01_shap_summary_transformed.png",
                bbox_inches="tight", facecolor="white", dpi=170)
    plt.close("all")
    META.append({"code": "D01_shap_summary_transformed",
                 "file": "figures_d/D01_shap_summary_transformed.png",
                 "title": "D01  SHAP summary (model feature space)",
                 "note": "Standard TreeSHAP dot summary for the 20 strongest encoded columns. "
                         "Colour is the feature value (red = high). One-hot levels and missing "
                         "indicators appear individually here; D02-D11 aggregate them back to "
                         "the 16 business variables.", "group": "SHAP"})
    print("[person_d] wrote D01_shap_summary_transformed.png")
except Exception as exc:
    print("[person_d] D01 skipped:", type(exc).__name__, str(exc)[:150])

# ----------------------------------------------------------------------
# D02 - beeswarm on the 16 business features
# ----------------------------------------------------------------------
order = global_tbl["feature"].tolist()
idx = [BUSINESS.index(c) for c in order]
fig, ax = plt.subplots(figsize=(9.2, 6.4))
rng = np.random.default_rng(42)
sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 100))
for k, j in enumerate(idx):
    ypos = k + rng.uniform(-0.24, 0.24, size=len(S))
    ax.scatter(S[:, j], ypos, c=C[:, j], cmap="coolwarm", s=8,
               alpha=0.72, linewidths=0, vmin=0, vmax=100)
ax.axvline(0, color="#94A3B8", lw=0.9, ls="--")
ax.set_yticks(range(len(order)))
ax.set_yticklabels([c.replace("_", " ") for c in order], fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("SHAP value  (contribution to log(1 + price); right = pushes price up)")
ax.set_title("D02  Which features move each prediction, and in which direction")
cb = fig.colorbar(sm, ax=ax, pad=0.13, shrink=0.42, aspect=18)
cb.set_label("Feature value percentile  (categoricals: price tier of the level)", fontsize=8)
cb.ax.tick_params(labelsize=8)
footnote(ax, "803 held-out listings x 16 features. Exact TreeSHAP values; one-hot and missing-indicator "
             "columns summed back to their source variable (additivity preserved).")
save(fig, "D02_shap_beeswarm_business",
     "D02  SHAP beeswarm (business features)",
     "Every dot is one test car. Low mileage / low age / high horsepower sit on the "
     "positive side; the reverse on the negative side. Width of the cloud shows how "
     "much the feature matters across the fleet.", "SHAP")

# ----------------------------------------------------------------------
# D03 - global importance
# ----------------------------------------------------------------------
gt = global_tbl.iloc[::-1]
fig, ax = plt.subplots(figsize=(8.6, 5.6))
bars = ax.barh([c.replace("_", " ") for c in gt["feature"]], gt["mean_abs_shap"],
               color=BLUE, height=0.68)
for k, (v, s) in enumerate(zip(gt["mean_abs_shap"], gt["sign_positive_share"])):
    ax.text(v + 0.002, k, f"{v:.3f}", va="center", fontsize=8, color=GREY)
ax.set_xlabel("Mean |SHAP|  (average absolute contribution to log price)")
ax.set_title("D03  Global feature importance from SHAP")
ax.set_xlim(0, float(gt["mean_abs_shap"].max()) * 1.18)
footnote(ax, "Ranking is on held-out predictions, not on training gain. Compare with D10 "
             "(permutation importance) and D17 (four ranking methods).")
save(fig, "D03_shap_global_importance",
     "D03  Global SHAP importance",
     "Mean absolute SHAP value per feature, averaged over 803 test cars. This is the "
     "SHAP analogue of the permutation-importance table in Person C's report.", "SHAP")

# ----------------------------------------------------------------------
# D04-D06 - SHAP dependence for the three dominant numeric features
# ----------------------------------------------------------------------
def dependence(feat, color_feat, code, title, xlabel, note):
    j = BUSINESS.index(feat)
    x = pd.to_numeric(X_test[feat], errors="coerce").to_numpy(dtype=float)
    col = pd.to_numeric(X_test[color_feat], errors="coerce").to_numpy(dtype=float)
    ok = ~np.isnan(x)
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    sc = ax.scatter(x[ok], S[ok, j], c=col[ok], cmap="viridis", s=13,
                    alpha=0.72, linewidths=0)
    q = np.nanquantile(x[ok], np.linspace(0, 1, 16))
    centres, means = [], []
    for lo, hi in zip(q[:-1], q[1:]):
        m = ok & (x >= lo) & (x <= hi)
        if m.sum() > 3:
            centres.append(float(np.mean(x[m]))); means.append(float(np.mean(S[m, j])))
    ax.plot(centres, means, color=RED, lw=2.2, marker="o", ms=3.5,
            label="Binned mean SHAP")
    ax.axhline(0, color="#94A3B8", lw=0.9, ls="--")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"SHAP value for {feat.replace('_', ' ')}")
    ax.set_title(title)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, shrink=0.8)
    cb.set_label(f"Interaction colour: {color_feat.replace('_', ' ')}", fontsize=8)
    ax.legend(frameon=False, fontsize=8, loc="best")
    footnote(ax, note + " A SHAP value of +0.10 is roughly +10.5% on price.")
    save(fig, code, title, note, "SHAP")


dependence("car_age_proxy", "mileage", "D04_shap_dependence_age",
           "D04  SHAP dependence: car age", "Car age proxy (years)",
           "Each dot is a test car. The red line is the average SHAP value within age bins. "
           "Colour by mileage reveals the age x mileage overlap: older cars also tend to have "
           "more miles, so the two features share explanatory credit.")
dependence("mileage", "car_age_proxy", "D05_shap_dependence_mileage",
           "D05  SHAP dependence: mileage", "Mileage (miles)",
           "Mileage is the single strongest driver. Its SHAP contribution turns negative "
           "quickly and flattens at high mileage - the same diminishing-returns pattern "
           "as the partial-dependence curves in Person B and C. Colour by car age.")
dependence("horsepower", "engine_displacement_l", "D06_shap_dependence_horsepower",
           "D06  SHAP dependence: horsepower", "Horsepower (HP)",
           "Power raises predicted price, but the spread at any given HP is wide because "
           "brand, model and age still dominate. Colour by engine displacement.", )

# ----------------------------------------------------------------------
# D07 - accident flag (research question 3)
# ----------------------------------------------------------------------
j = BUSINESS.index("has_reported_accident")
flag = X_test["has_reported_accident"].to_numpy()
s1, s0 = S[flag == 1, j], S[flag == 0, j]
gap = 100 * np.expm1(float(s1.mean() - s0.mean()))
fig, ax = plt.subplots(figsize=(7.6, 4.8))
rng = np.random.default_rng(7)
y_floor = float(min(s0.min(), s1.min())) - 0.004
for k, (arr, lab, col) in enumerate([(s0, "No accident reported", BLUE),
                                     (s1, "Accident / damage reported", RED)]):
    ax.scatter(k + rng.uniform(-0.13, 0.13, len(arr)), arr, s=12, alpha=0.4,
               color=col, linewidths=0, zorder=2)
    ax.boxplot(arr, positions=[k], widths=0.36, showfliers=False,
               patch_artist=True, zorder=3,
               boxprops=dict(facecolor="white", edgecolor=col, lw=1.5),
               medianprops=dict(color=col, lw=2))
    ax.text(k, y_floor, f"n = {len(arr)}", ha="center", va="top",
            fontsize=8, color=GREY)
ax.set_ylim(bottom=y_floor - 0.005)
ax.set_xticks([0, 1]); ax.set_xticklabels(["No accident reported", "Accident / damage reported"])
ax.axhline(0, color="#94A3B8", lw=0.9, ls="--")
ax.set_ylabel("SHAP value of the accident flag")
ax.set_title(f"D07  Accident history: a small, consistently negative shift ({gap:.1f}%)")
pct_axis(ax)
footnote(ax, "SHAP-based model contrast only. Person B's OLS estimate is -8.6% "
             "(95% CI -11.4% to -5.6%); Person C's counterfactual for XGBoost is -3.8%. "
             "All are predictive associations, not causal effects.")
save(fig, "D07_shap_dependence_accident",
     "D07  Accident flag SHAP distribution",
     "The accident indicator barely moves individual predictions. Its SHAP values cluster "
     "near zero, which explains the near-zero permutation importance despite a stable "
     "negative average effect.", "SHAP")

# ----------------------------------------------------------------------
# D08 - local waterfall for three representative listings
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2))
for ax, (label, i) in zip(axes, d["sel"].items()):
    contrib = S[i].copy()
    order_i = np.argsort(-np.abs(contrib))
    items = [(BUSINESS[k].replace("_", " "), contrib[k]) for k in order_i[:9]]
    items.append((f"Other {len(BUSINESS) - 9} features", contrib[order_i[9:]].sum()))
    running = base_value
    for k, (name, v) in enumerate(items):
        ax.bar(k, v, bottom=running, width=0.66,
               color=BLUE if v > 0 else RED, alpha=0.9)
        running += v
        ax.plot([k - 0.43, k + 0.43], [running, running], color="#94A3B8", lw=0.7)
    ax.axhline(base_value, color="#64748B", lw=1, ls="--")
    ax.bar(len(items), pred_log[i] - base_value, bottom=base_value, width=0.66,
           color="#CBD5E1", edgecolor=GREY, lw=1)
    ax.relim(); ax.autoscale_view()
    y0, y1 = ax.get_ylim(); span = max(y1 - y0, 0.2)
    ax.set_ylim(y0 - 0.05 * span, y1 + 0.16 * span)
    ax.text(len(items), pred_log[i] + 0.03 * span, f"${pred_price[i]:,.0f}",
            ha="center", va="bottom", fontsize=8.5, color=BLUE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9))
    ax.set_xticks(range(len(items) + 1))
    ax.set_xticklabels([n for n, _ in items] + ["Predicted"], rotation=52, ha="right", fontsize=7.3)
    ax.set_ylabel("log(1 + price)")
    row = test.iloc[i]
    ax.set_title(f"{label}  |  Actual ${price_test[i]:,.0f}\n"
                 f"{str(row['brand_model'])[:30]} ({int(row['model_year'])}, "
                 f"{int(row['mileage']):,} mi)", fontsize=9.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
fig.suptitle("D08  Local explanations: how a single asking price is assembled",
             fontsize=13, fontweight="bold", y=0.99)
note = ("Each bar is the SHAP contribution of one business feature, starting from the "
        "model's average log-price. Blue raises the price, red lowers it. Three test cars "
        "near the 10th, 50th and 90th price percentiles.")
fig.text(0.01, 0.005, note, fontsize=8, color="#718096")
save(fig, "D08_shap_waterfall_three_cars",
     "D08  Local SHAP waterfall (three cars)", note, "SHAP",
     rect=[0, 0.04, 1, 0.93])

# ----------------------------------------------------------------------
# D09 - SHAP heatmap across the price spectrum
# ----------------------------------------------------------------------
take = np.argsort(pred_price)
take = take[np.linspace(0, len(take) - 1, 70).astype(int)]
order9 = [BUSINESS.index(c) for c in global_tbl["feature"].tolist()]
M = S[np.ix_(take, order9)].T
lim = float(np.percentile(np.abs(M), 96))
fig, ax = plt.subplots(figsize=(10.5, 5.4))
im = ax.imshow(M, aspect="auto", cmap="coolwarm", vmin=-lim, vmax=lim,
               interpolation="nearest")
ax.set_yticks(range(len(order9)))
ax.set_yticklabels([c.replace("_", " ") for c in global_tbl["feature"]], fontsize=8.5)
ax.set_xlabel("Test cars ordered from cheapest to most expensive prediction")
ax.set_title("D09  SHAP heatmap across the price spectrum")
cb = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.8)
cb.set_label("SHAP value (log price)", fontsize=8)
ax2 = ax.twinx()
ax2.plot(range(len(take)), pred_price[take], color="#1A2230", lw=1.8)
ax2.set_ylim(0, float(np.percentile(pred_price, 99)) * 1.05)
ax2.set_yticks([])
ax2.set_ylabel("")
ax2.text(0.99, 0.97, "Black line: predicted price (cheap to expensive)",
         transform=ax2.transAxes, ha="right", va="top", fontsize=8, color="#1A2230",
         bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CBD5E1", alpha=0.9))
footnote(ax, "70 test cars, sampled evenly across predicted price. Expensive cars are "
             "pushed up mainly by brand_model / horsepower, cheap ones down by age and mileage.")
save(fig, "D09_shap_heatmap_price_spectrum",
     "D09  SHAP heatmap across the price spectrum",
     "Rows are features ranked by global importance; columns are cars from cheap to "
     "expensive. The black line is the predicted price.", "SHAP")

# ----------------------------------------------------------------------
# D10 - SHAP vs permutation importance
# ----------------------------------------------------------------------
perm = pd.read_csv(PC / "person_c_permutation_importance.csv")
m = global_tbl.merge(perm, left_on="feature", right_on="feature", how="inner")
rho = spearmanr(m["mean_abs_shap"], m["importance_drop_R2"]).statistic
fig, ax = plt.subplots(figsize=(7.8, 5.4))
ax.scatter(m["mean_abs_shap"], m["importance_drop_R2"], s=42, color=BLUE, zorder=3)
for k, (_, r) in enumerate(m.iterrows()):
    if k < 6:
        ax.annotate(r["feature"].replace("_", " "),
                    (r["mean_abs_shap"], r["importance_drop_R2"]),
                    fontsize=8, xytext=(5, 4), textcoords="offset points", color=GREY)
ax.set_xlabel("Mean |SHAP|  (this deliverable)")
ax.set_ylabel("Drop in test R2 when shuffled (Person C)")
ax.set_title(f"D10  Two importance definitions agree (Spearman rho = {rho:.2f})")
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
footnote(ax, "Permutation importance is measured on test R2; SHAP is measured on the "
             "model output in log-price. Different scales, but the same ordering at the top. "
             "The unlabelled cluster near the origin contains the ten low-importance features.")
save(fig, "D10_shap_vs_permutation",
     "D10  SHAP vs permutation importance",
     "A cross-check that the new SHAP results reproduce Person C's independent "
     "permutation ranking, so the two parts of the project tell one story.", "SHAP")

# ----------------------------------------------------------------------
# D11 - SHAP interaction matrix (off-diagonal only)
# ----------------------------------------------------------------------
if d["interaction"] is not None:
    I = d["interaction"].copy()
    top = global_tbl["feature"].tolist()[:10]
    ii = [BUSINESS.index(c) for c in top]
    sub = I[np.ix_(ii, ii)].copy()
    np.fill_diagonal(sub, 0.0)
    vmax = float(np.percentile(sub, 98)) or 1.0
    fig, ax = plt.subplots(figsize=(8.4, 6.6))
    im = ax.imshow(sub, cmap="Blues", vmin=0, vmax=vmax)
    labs = [c.replace("_", " ") for c in top]
    ax.set_xticks(range(len(top))); ax.set_xticklabels(labs, rotation=50, ha="right", fontsize=8)
    ax.set_yticks(range(len(top))); ax.set_yticklabels(labs, fontsize=8)
    for a in range(len(top)):
        for b in range(len(top)):
            if a != b and sub[a, b] > 0.55 * vmax:
                ax.text(b, a, f"{sub[a, b]:.3f}", ha="center", va="center",
                        fontsize=6.3, color=RED)
    ax.set_title("D11  SHAP interaction strength (mean |interaction|)")
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Mean absolute SHAP interaction (log price)", fontsize=8)
    footnote(ax, "Computed with TreeSHAP interaction values on 120 test cars, then aggregated "
                 "to business features. Diagonal (main effects) is set to zero so only "
                 "pairwise interactions are visible.")
    save(fig, "D11_shap_interaction_heatmap",
         "D11  SHAP interaction heatmap",
         "Where two features share credit. The strongest off-diagonal pairs are the "
         "correlated age / mileage / miles-per-year block.", "SHAP")

# ----------------------------------------------------------------------
# D12 - Individual Conditional Expectation
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
for ax, grid, ice, pdp, xlab, title in [
        (axes[0], d["g_age"], d["ice_age"], d["pdp_age"], "Car age proxy (years)",
         "ICE: car age"),
        (axes[1], d["g_mil"], d["ice_mil"], d["pdp_mil"], "Mileage (thousand miles)",
         "ICE: mileage")]:
    xx = grid / 1000 if "mileage" in xlab.lower() else grid
    yy = 100 * np.expm1(ice)
    ax.plot(xx, yy.T, color="#A9B8CC", lw=0.7, alpha=0.16)
    ax.plot(xx, 100 * np.expm1(pdp), color=BLUE, lw=2.6, label="Average (PDP)")
    ax.axhline(0, color="#94A3B8", lw=0.9, ls="--")
    ax.set_xlabel(xlab); ax.set_ylabel("Predicted price change vs. baseline (%)")
    ax.set_title(title); ax.legend(frameon=False, fontsize=8)
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
fig.suptitle("D12  Individual conditional expectation: one grey line per car",
             fontsize=13, fontweight="bold", y=1.02)
note = ("Each grey line forces one feature to the grid value for a single car, with all "
        "other fields held at their observed values; miles/year moves with the feature. "
        "The spread of grey lines shows effect heterogeneity hidden by the average curve.")
fig.text(0.01, -0.04, note, fontsize=8, color="#718096")
save(fig, "D12_ice_age_mileage",
     "D12  ICE curves for age and mileage", note, "Other explanation charts")

# ----------------------------------------------------------------------
# D13 - Accumulated Local Effects vs PDP
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
for ax, edges, ale, grid, pdp, xlab, title in [
        (axes[0], d["e_age"], d["a_age"], d["g_age"], d["pdp_age"],
         "Car age proxy (years)", "ALE: car age"),
        (axes[1], d["e_mil"], d["a_mil"], d["g_mil"], d["pdp_mil"],
         "Mileage (thousand miles)", "ALE: mileage")]:
    ex = edges / 1000 if "mileage" in xlab.lower() else edges
    gx = grid / 1000 if "mileage" in xlab.lower() else grid
    a = 100 * np.expm1(ale - ale[0])
    p = 100 * np.expm1(pdp - pdp[0])
    ax.plot(ex, a, color=BLUE, lw=2.5, marker="o", ms=3, label="ALE (local, correlation-safe)")
    ax.plot(gx, p, color="#E07B39", lw=2, ls="--", label="PDP (marginal average)")
    ax.axhline(0, color="#94A3B8", lw=0.9, ls="--")
    ax.set_xlabel(xlab); ax.set_ylabel("Price change from the lowest value (%)")
    ax.set_title(title); ax.legend(frameon=False, fontsize=8)
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
fig.suptitle("D13  Accumulated local effects: a remedy for correlated age and mileage",
             fontsize=13, fontweight="bold", y=1.02)
note = ("ALE averages prediction changes only WITHIN local quantile bins, so it never "
        "evaluates a 1-year-old car with 200,000 miles. Both curves are re-centred at "
        "their lowest value; differences show how much PDP is shaped by unrealistic rows.")
fig.text(0.01, -0.04, note, fontsize=8, color="#718096")
save(fig, "D13_ale_age_mileage",
     "D13  ALE vs PDP for age and mileage", note, "Other explanation charts")

# ----------------------------------------------------------------------
# D14 - 2-D partial dependence interaction
# ----------------------------------------------------------------------
G = 100 * np.expm1(d["grid2"] - d["grid2"][0, 0])
fig, ax = plt.subplots(figsize=(8.2, 5.4))
cn = ax.contourf(d["mil_2d"] / 1000, d["age_2d"], G, levels=16, cmap="RdBu_r")
ax.contour(d["mil_2d"] / 1000, d["age_2d"], G, levels=8, colors="white",
           linewidths=0.5, alpha=0.55)
ax.set_xlabel("Mileage (thousand miles)"); ax.set_ylabel("Car age proxy (years)")
ax.set_title("D14  Joint effect of age and mileage on predicted price")
cb = fig.colorbar(cn, ax=ax, shrink=0.85)
cb.set_label("Predicted price vs. new / 0-mile baseline (%)", fontsize=8)
ax.text(0.97, 0.05, "Sparse region:\nvery young + very high miles",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CBD5E1", alpha=0.85))
footnote(ax, "Average prediction over 350 training cars at each grid cell, with miles/year "
             "recomputed. Contour curvature means the two features interact; the bottom-right "
             "corner is barely supported by real listings.")
save(fig, "D14_pdp_interaction_age_mileage",
     "D14  Two-way PDP: age x mileage",
     "A joint partial-dependence surface. It shows interaction, but also inherits the "
     "PDP caveat - parts of the grid contain almost no real cars.", "Other explanation charts")

# ----------------------------------------------------------------------
# D15 - OLS coefficients with confidence intervals
# ----------------------------------------------------------------------
ols = pd.read_csv(PB / "person_b_ols_coefficients.csv")
acc = "accident_At least 1 accident or damage reported"
top = ols.sort_values("abs_coef", ascending=False).head(17)
if acc not in top["feature"].tolist():
    top = pd.concat([top, ols[ols["feature"] == acc]])
top = top.sort_values("coef")
fig, ax = plt.subplots(figsize=(8.8, 6.6))
yv = np.arange(len(top))
ax.errorbar(top["coef"], yv,
            xerr=[top["coef"] - top["ci95_low"], top["ci95_high"] - top["coef"]],
            fmt="o", ms=4.5, color=BLUE, ecolor="#93A9CC", elinewidth=1.3,
            capsize=2.5, linestyle="none")
ax.axvline(0, color=RED, lw=1.1, ls="--")
ax.set_yticks(yv)
def coef_label(s):
    return "accident (reported)" if "At least 1 accident" in s else s.replace("_", " ")
ax.set_yticklabels([coef_label(s) for s in top["feature"]], fontsize=8)
ax.set_xlabel("OLS coefficient on log(1 + price), with 95% HC3 CI")
ax.set_title("D15  Interpretable-model coefficients: direction and uncertainty")
xmin, xmax = float(top["ci95_low"].min()), float(top["ci95_high"].max())
ax.set_xlim(xmin - 0.06, xmax + 0.30)
for k, (_, r) in enumerate(top.iterrows()):
    ax.text(xmax + 0.02, k, f"{r['pct_effect']:+.1f}%", va="center",
            fontsize=7.5, color=GREY)
footnote(ax, "Replotted from Person B's person_b_ols_coefficients.csv. Percent labels are "
             "exp(coef)-1. The accident row is the formal -8.6% estimate "
             "(95% CI -11.4% to -5.6%) quoted in the presentation.")
save(fig, "D15_ols_coefficient_forest",
     "D15  OLS coefficient forest plot",
     "The classical explanation layer: signed effects with confidence intervals, "
     "including the project's headline accident estimate.", "Other explanation charts")

# ----------------------------------------------------------------------
# D16 - residual / calibration diagnostics
# ----------------------------------------------------------------------
res = y_test - pred_log
fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.8))
ax = axes[0, 0]
ax.scatter(y_test, pred_log, s=9, color=BLUE, alpha=0.45, linewidths=0)
lims = [min(y_test.min(), pred_log.min()) - 0.05, max(y_test.max(), pred_log.max()) + 0.05]
ax.plot(lims, lims, color=RED, lw=1.2, ls="--")
ax.set_xlabel("Actual log(1 + price)"); ax.set_ylabel("Predicted log(1 + price)")
ax.set_title(f"(a) Fit on held-out data: R2 = {d['repro']['R2_log']:.3f}")

ax = axes[0, 1]
ax.scatter(pred_log, res, s=9, color=BLUE, alpha=0.45, linewidths=0)
q = np.quantile(pred_log, np.linspace(0, 1, 13))
for lo, hi in zip(q[:-1], q[1:]):
    m = (pred_log >= lo) & (pred_log <= hi)
    ax.plot([pred_log[m].mean()] * 2, [np.quantile(res[m], 0.1), np.quantile(res[m], 0.9)],
            color=RED, lw=1.5)
ax.axhline(0, color="#94A3B8", lw=1, ls="--")
ax.set_xlabel("Predicted log(1 + price)"); ax.set_ylabel("Residual (actual - predicted)")
ax.set_title("(b) Residuals: red bars show the 10th-90th range by bin")

ax = axes[1, 0]
bins = pd.qcut(pred_price, 8, duplicates="drop")
g = pd.DataFrame({"bin": bins, "err": np.abs(pred_price - price_test) / price_test})
med = g.groupby("bin", observed=True)["err"].median().to_numpy() * 100
p90 = g.groupby("bin", observed=True)["err"].quantile(0.9).to_numpy() * 100
x = np.arange(len(med))
ax.bar(x - 0.19, med, 0.38, color=BLUE, label="Median absolute % error")
ax.bar(x + 0.19, p90, 0.38, color=LIGHT, label="90th percentile")
ax.set_xticks(x); ax.set_xticklabels([f"Q{i+1}" for i in x], fontsize=8)
ax.set_xlabel("Octile of predicted price (cheap to expensive)")
ax.set_ylabel("Absolute percentage error")
ax.set_title("(c) Absolute error is highest at both price extremes")
ax.legend(frameon=False, fontsize=8)

ax = axes[1, 1]
ax.hist(res, bins=40, color=LIGHT, edgecolor="white", density=True)
xs = np.linspace(res.min(), res.max(), 200)
ax.plot(xs, np.exp(-0.5 * ((xs - res.mean()) / res.std()) ** 2) /
        (res.std() * np.sqrt(2 * np.pi)), color=RED, lw=1.6, label="Normal reference")
ax.axvline(0, color="#64748B", lw=1, ls="--")
ax.set_xlabel("Residual on log(1 + price)"); ax.set_ylabel("Density")
ax.set_title("(d) Residual distribution"); ax.legend(frameon=False, fontsize=8)
for a in axes.ravel():
    a.grid(color=GRID, lw=0.5); a.set_axisbelow(True)
fig.suptitle("D16  Where the model is reliable, and where it is not",
             fontsize=13, fontweight="bold", y=1.005)
note = ("All panels use the 803 held-out listings. Error dispersion varies with the "
        "price level (largest at both ends), which is why Person C reports conformal "
        "price ranges rather than a single number.")
fig.text(0.01, -0.005, note, fontsize=8, color="#718096")
save(fig, "D16_residual_diagnostics",
     "D16  Residual and calibration diagnostics", note, "Other explanation charts")

# ----------------------------------------------------------------------
# D17 - four importance rankings side by side
# ----------------------------------------------------------------------
ebm = pd.read_csv(PB / "person_b_feature_importance_ebm.csv")
rename = {"accident": "has_reported_accident", "clean_title": "has_clean_title",
          "transmission": "transmission_type"}
ebm["feature"] = ebm["feature"].replace(rename)
methods = {
    "SHAP mean |value|": global_tbl.set_index("feature")["mean_abs_shap"],
    "Permutation (drop R2)": perm.set_index("feature")["importance_drop_R2"],
    "EBM |shape|": ebm.set_index("feature")["EBM_importance"],
    "XGBoost gain": pd.Series(d["gain_b"], index=BUSINESS),
}
rank = pd.DataFrame({k: v.rank(ascending=False) for k, v in methods.items()})
top10 = global_tbl["feature"].tolist()[:10]
R = rank.reindex(top10)
fig, ax = plt.subplots(figsize=(8.4, 5.6))
im = ax.imshow(R.to_numpy(), cmap="Blues_r", vmin=1, vmax=16, aspect="auto")
ax.set_xticks(range(len(methods)))
ax.set_xticklabels(["SHAP mean |value|", "Permutation\n(drop R2)",
                    "EBM |shape|", "XGBoost gain"], fontsize=8.2)
ax.set_yticks(range(len(top10)))
ax.set_yticklabels([c.replace("_", " ") for c in top10], fontsize=8.5)
for a in range(len(top10)):
    for b in range(len(methods)):
        val = R.iloc[a, b]
        ax.text(b, a, "-" if pd.isna(val) else f"{int(val)}", ha="center", va="center",
                fontsize=9, color=RED if (not pd.isna(val) and val > 9) else "#1A2230")
ax.set_title("D17  Do all explanation methods rank the same drivers?")
cb = fig.colorbar(im, ax=ax, shrink=0.8)
cb.set_label("Rank (1 = most important, dash = not in that model)", fontsize=8)
footnote(ax, "SHAP / permutation / XGBoost gain come from the tuned tree model; EBM "
             "importance is Person B's additive model. A '-' means that feature is not "
             "part of the EBM specification.")
save(fig, "D17_importance_consensus",
     "D17  Importance-ranking consensus",
     "A compact cross-model check: age, mileage and horsepower lead under every "
     "explanation method, while brand_model matters mainly to the tree pipeline.",
     "Other explanation charts")

# ----------------------------------------------------------------------
# HTML gallery
# ----------------------------------------------------------------------
groups = {}
for m in META:
    groups.setdefault(m["group"], []).append(m)
cards = []
for gname, items in groups.items():
    cards.append(f'<h2>{gname}</h2><div class="grid">')
    for m in items:
        cards.append(
            f'<figure><img src="{m["file"]}" alt="{m["title"]}" loading="lazy">'
            f'<figcaption><strong>{m["title"]}</strong><p>{m["note"]}</p>'
            f'<span>{m["code"]}.png</span></figcaption></figure>')
    cards.append("</div>")
summary = json.loads((TAB / "person_d_summary.json").read_text(encoding="utf-8"))
rp = summary["reproduction"]
html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Person D - SHAP &amp; Explanation Charts</title>
<style>
:root {{ --blue:#1E4FA8; --ink:#1A2230; --muted:#5A6B82; --line:#E2E8F0; --bg:#F7F9FC; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
  font-family:"Segoe UI",Arial,"Microsoft YaHei",sans-serif; }}
header {{ background:linear-gradient(120deg,#0E3F8C,#1E4FA8 55%,#3D7BD9);
  color:#fff; padding:38px 6vw 30px; }}
header h1 {{ margin:0 0 8px; font-size:28px; }}
header p {{ margin:4px 0; color:#DCE9FA; font-size:14px; }}
.badges {{ margin-top:16px; display:flex; gap:10px; flex-wrap:wrap; }}
.badge {{ background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.28);
  border-radius:20px; padding:6px 14px; font-size:12.5px; }}
main {{ max-width:1280px; margin:0 auto; padding:26px 4vw 60px; }}
h2 {{ color:var(--blue); font-size:19px; margin:34px 0 16px;
  border-bottom:2px solid var(--line); padding-bottom:9px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(430px,1fr)); gap:20px; }}
figure {{ margin:0; background:#fff; border:1px solid var(--line); border-radius:12px;
  overflow:hidden; box-shadow:0 2px 10px rgba(20,50,100,.06); }}
figure img {{ width:100%; display:block; border-bottom:1px solid var(--line); }}
figcaption {{ padding:15px 18px 18px; }}
figcaption strong {{ font-size:14.5px; color:var(--blue); }}
figcaption p {{ margin:8px 0 10px; font-size:12.5px; line-height:1.62; color:var(--muted); }}
figcaption span {{ font-size:11px; color:#94A3B8; font-family:Consolas,monospace; }}
.note {{ background:#fff; border:1px solid var(--line); border-left:4px solid var(--blue);
  border-radius:8px; padding:16px 20px; margin-top:24px; font-size:13px;
  line-height:1.75; color:var(--muted); }}
</style></head><body>
<header><h1>Person D - SHAP &amp; Explanation Charts</h1>
<p>Used-car listing price | exact TreeSHAP on the tuned XGBoost model, plus model-agnostic explanation curves</p>
<div class="badges"><span class="badge">3,205 train / 803 held-out listings</span>
<span class="badge">Test R2 (log) {rp['R2_log']:.3f} | RMSE {rp['RMSE_log']:.3f}</span>
<span class="badge">shap {summary['versions']['shap']} / xgboost 2.1.3</span>
<span class="badge">{len(META)} charts</span></div></header>
<main>
<div class="note"><strong>How these were produced.</strong> The tuned XGBoost pipeline from
Person C was rebuilt with the identical feature contract, train/test split and the best
hyper-parameters stored in <code>person_c_cv_tuning_results.csv</code>. Exact TreeSHAP values
were computed for all 803 held-out cars; one-hot and missing-indicator columns were summed
back to their 16 business variables (additivity error
{summary['shap']['additivity_error']:.1e}). SHAP numbers are contributions to
log(1 + price), so +0.10 is roughly +10.5% on price. All effects are predictive
associations in cross-sectional asking prices, not causal depreciation.</div>
{''.join(cards)}
<div class="note"><strong>Files.</strong> <code>figures_d/</code> holds the PNGs,
<code>tables/</code> holds the per-car SHAP matrix, global importance, interaction matrix,
ICE / ALE / PDP grids and the reproduction check. Read <code>README.md</code> for the
method notes and limitations.</div>
</main></body></html>"""
(HERE / "index.html").write_text(html, encoding="utf-8")
print("[person_d] wrote index.html with", len(META), "charts")
(HERE / "figure_manifest.json").write_text(
    json.dumps(META, indent=2, ensure_ascii=False), encoding="utf-8")
