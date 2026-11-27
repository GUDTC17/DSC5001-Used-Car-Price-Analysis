from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).resolve().parent
SOURCE = BASE_DIR / "used_cars.csv"
OUTPUT = BASE_DIR
DATA_DIR = OUTPUT
FIG_DIR = OUTPUT / "figures"
REFERENCE_YEAR = 2024
RANDOM_STATE = 42
FONT_REGULAR = Path(r"C:\Windows\Fonts\arial.ttf")
FONT_BOLD = Path(r"C:\Windows\Fonts\arialbd.ttf")


def get_font(size: int, bold: bool = False):
    path = FONT_BOLD if bold else FONT_REGULAR
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def parse_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype("string").str.replace(r"[^0-9.]", "", regex=True), errors="coerce")


def extract_engine_features(engine: pd.Series) -> pd.DataFrame:
    text = engine.fillna("").astype(str)
    horsepower = pd.to_numeric(text.str.extract(r"(?i)(\d+(?:\.\d+)?)\s*HP", expand=False), errors="coerce")
    displacement = pd.to_numeric(text.str.extract(r"(?i)(\d+(?:\.\d+)?)\s*L(?:\s|$)", expand=False), errors="coerce")
    cylinders = pd.to_numeric(text.str.extract(r"(?i)\bV(\d{1,2})\b", expand=False), errors="coerce")
    cylinder_words = pd.to_numeric(text.str.extract(r"(?i)(\d{1,2})\s*Cylinder", expand=False), errors="coerce")
    cylinders = cylinders.fillna(cylinder_words)
    forced_induction = text.str.contains(r"(?i)turbo|supercharg", regex=True).astype(int)
    return pd.DataFrame({
        "horsepower": horsepower,
        "engine_displacement_l": displacement,
        "cylinders": cylinders,
        "forced_induction": forced_induction,
    })


def new_chart(title: str, width: int = 1400, height: int = 820):
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((60, 25), title, fill="#1F1F1F", font=get_font(32, True))
    return image, draw, (120, 110, width - 65, height - 100)


def axes(draw, box, xlabel: str, ylabel: str):
    x0, y0, x1, y1 = box
    draw.line((x0, y1, x1, y1), fill="#555555", width=3)
    draw.line((x0, y0, x0, y1), fill="#555555", width=3)
    draw.text(((x0 + x1) // 2 - 140, y1 + 42), xlabel, fill="#333333", font=get_font(21))
    draw.text((10, y0 + 5), ylabel, fill="#333333", font=get_font(20))


def histogram(values, title: str, xlabel: str, name: str, bins: int, color: str):
    values = np.asarray(pd.Series(values).dropna(), dtype=float)
    counts, edges = np.histogram(values, bins=bins)
    image, draw, box = new_chart(title)
    axes(draw, box, xlabel, "Listings")
    x0, y0, x1, y1 = box
    maximum = max(int(counts.max()), 1)
    width = (x1 - x0) / len(counts)
    for index, count in enumerate(counts):
        left = x0 + index * width
        top = y1 - count / maximum * (y1 - y0)
        draw.rectangle((left, top, left + width - 1, y1), fill=color)
    draw.text((x0, y1 + 8), f"{edges[0]:,.1f}", fill="#555555", font=get_font(17))
    draw.text((x1 - 130, y1 + 8), f"{edges[-1]:,.1f}", fill="#555555", font=get_font(17))
    image.save(FIG_DIR / name)


def scatter(x, y, title: str, xlabel: str, ylabel: str, name: str, color: str):
    data = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(data) > 2500:
        data = data.sample(2500, random_state=RANDOM_STATE)
    image, draw, box = new_chart(title)
    axes(draw, box, xlabel, ylabel)
    x0, y0, x1, y1 = box
    xmin, xmax = data.x.min(), data.x.max()
    ymin, ymax = data.y.min(), data.y.max()
    for xv, yv in data.itertuples(index=False):
        px = x0 + (xv - xmin) / max(xmax - xmin, 1e-9) * (x1 - x0)
        py = y1 - (yv - ymin) / max(ymax - ymin, 1e-9) * (y1 - y0)
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=color)
    draw.text((x0 + 8, y0 + 8), f"n = {len(data):,}", fill="#555555", font=get_font(18))
    image.save(FIG_DIR / name)


def horizontal_bar(labels, values, title: str, xlabel: str, name: str, color: str):
    image, draw, box = new_chart(title)
    x0, y0, x1, y1 = box
    label_width = 370
    maximum = max(float(max(values)), 1e-9)
    row_height = (y1 - y0) / len(labels)
    for index, (label, value) in enumerate(zip(labels, values)):
        center = y0 + (index + 0.5) * row_height
        draw.text((x0, center - 12), str(label)[:34], fill="#333333", font=get_font(19))
        right = x0 + label_width + value / maximum * (x1 - x0 - label_width - 100)
        draw.rectangle((x0 + label_width, center - 12, right, center + 12), fill=color)
        draw.text((right + 7, center - 11), f"{value:,.1f}", fill="#333333", font=get_font(17))
    draw.text(((x0 + x1) // 2 - 80, y1 + 38), xlabel, fill="#333333", font=get_font(21))
    image.save(FIG_DIR / name)


def heatmap(corr: pd.DataFrame, name: str):
    image, draw, box = new_chart("Correlation matrix for numerical variables", 1450, 950)
    labels = list(corr.columns)
    x0, y0, x1, y1 = box
    size = min((x1 - x0 - 180) / len(labels), (y1 - y0 - 80) / len(labels))
    sx, sy = x0 + 180, y0 + 35
    for index, label in enumerate(labels):
        draw.text((sx + index * size + 2, sy - 28), label[:11], fill="#333333", font=get_font(14))
        draw.text((x0, sy + index * size + 10), label[:18], fill="#333333", font=get_font(16))
    for row in range(len(labels)):
        for column in range(len(labels)):
            value = float(corr.iloc[row, column])
            intensity = int(255 - 105 * abs(value))
            fill = (intensity, intensity, 255) if value >= 0 else (255, intensity, intensity)
            left, top = sx + column * size, sy + row * size
            draw.rectangle((left, top, left + size, top + size), fill=fill, outline="white")
            draw.text((left + 8, top + 10), f"{value:.2f}", fill="#111111", font=get_font(15))
    image.save(FIG_DIR / name)


OUTPUT.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

raw = pd.read_csv(SOURCE)
raw.insert(0, "record_id", np.arange(1, len(raw) + 1))
raw.to_csv(DATA_DIR / "used_cars_raw_copy.csv", index=False, encoding="utf-8-sig")

df = raw.copy()
df.columns = [column.strip().lower() for column in df.columns]
df["mileage"] = parse_numeric(df.pop("milage"))
df["price"] = parse_numeric(df["price"])
text_columns = ["brand", "model", "fuel_type", "engine", "transmission", "ext_col", "int_col", "accident", "clean_title"]
for column in text_columns:
    df[column] = df[column].astype("string").str.strip()

dash = "\u2013"
df["fuel_type"] = df["fuel_type"].replace({dash: pd.NA, "not supported": pd.NA}).fillna("Unknown")
df["accident"] = df["accident"].fillna("Unknown")
df["clean_title"] = df["clean_title"].fillna("Unknown")
df["ext_col"] = df["ext_col"].replace({dash: pd.NA}).fillna("Unknown")
df["int_col"] = df["int_col"].replace({dash: pd.NA}).fillna("Unknown")

df["has_reported_accident"] = df["accident"].map({
    "None reported": 0,
    "At least 1 accident or damage reported": 1,
    "Unknown": np.nan,
})
df["has_clean_title"] = df["clean_title"].map({"Yes": 1, "Unknown": np.nan})
df["car_age_proxy"] = REFERENCE_YEAR - df["model_year"]
df.loc[df["car_age_proxy"] < 0, "car_age_proxy"] = np.nan
df["miles_per_year"] = df["mileage"] / df["car_age_proxy"].clip(lower=1)
df["log_mileage"] = np.log1p(df["mileage"])
df["log_price"] = np.log1p(df["price"])
df["brand_model"] = df["brand"].fillna("Unknown") + "_" + df["model"].fillna("Unknown")
df = pd.concat([df, extract_engine_features(df["engine"])], axis=1)

original_for_duplicates = [column for column in raw.columns if column != "record_id"]
df["flag_duplicate"] = raw.drop(columns="record_id").duplicated(keep=False).values
df["flag_invalid_price"] = df["price"].isna() | (df["price"] <= 0)
df["flag_invalid_mileage"] = df["mileage"].isna() | (df["mileage"] < 0)
df["flag_invalid_year"] = ~df["model_year"].between(1900, REFERENCE_YEAR)
df["flag_extreme_price_review"] = df["price"] > 1_000_000
df["flag_extreme_mileage_review"] = df["mileage"] > 300_000
df["modeling_exclusion_reason"] = ""
implausible_maserati = (
    df["brand"].eq("Maserati")
    & df["model"].str.contains("Quattroporte", case=False, na=False)
    & df["model_year"].eq(2005)
    & df["price"].gt(2_000_000)
)
df.loc[implausible_maserati, "modeling_exclusion_reason"] = "Implausible 2005 Maserati listing price above $2M"
df.loc[df["flag_invalid_price"], "modeling_exclusion_reason"] = "Invalid or missing target price"
df.loc[df["flag_invalid_mileage"], "modeling_exclusion_reason"] = "Invalid or missing mileage"
df.loc[df["flag_invalid_year"], "modeling_exclusion_reason"] = "Invalid model year"
df["analysis_included"] = df["modeling_exclusion_reason"].eq("")

df.to_csv(DATA_DIR / "used_cars_cleaned_full.csv", index=False, encoding="utf-8-sig")
modeling = df[df["analysis_included"]].copy()
modeling.to_csv(DATA_DIR / "used_cars_modeling_clean.csv", index=False, encoding="utf-8-sig")

# Deterministic 80/20 split, approximately stratified across ten price quantiles.
price_bin = pd.qcut(modeling["price"], 10, duplicates="drop")
rng = np.random.default_rng(RANDOM_STATE)
test_index = []
for indices in modeling.groupby(price_bin, observed=True).groups.values():
    indices = np.asarray(list(indices))
    rng.shuffle(indices)
    test_index.extend(indices[: max(1, round(len(indices) * 0.20))])
test = modeling.loc[sorted(test_index)].copy()
train = modeling.drop(index=test.index).copy()
train["data_split"] = "train"
test["data_split"] = "test"

numeric_impute = ["horsepower", "engine_displacement_l", "cylinders", "has_reported_accident", "has_clean_title"]
train_medians = train[numeric_impute].median(numeric_only=True)
train_ready, test_ready = train.copy(), test.copy()
for column in numeric_impute:
    train_ready[column + "_missing"] = train_ready[column].isna().astype(int)
    test_ready[column + "_missing"] = test_ready[column].isna().astype(int)
    train_ready[column] = train_ready[column].fillna(train_medians[column])
    test_ready[column] = test_ready[column].fillna(train_medians[column])

train.sort_values("record_id").to_csv(DATA_DIR / "train_clean_unimputed.csv", index=False, encoding="utf-8-sig")
test.sort_values("record_id").to_csv(DATA_DIR / "test_clean_unimputed.csv", index=False, encoding="utf-8-sig")
train_ready.sort_values("record_id").to_csv(DATA_DIR / "train_model_ready.csv", index=False, encoding="utf-8-sig")
test_ready.sort_values("record_id").to_csv(DATA_DIR / "test_model_ready.csv", index=False, encoding="utf-8-sig")
pd.DataFrame({"variable": train_medians.index, "training_median": train_medians.values}).to_csv(
    DATA_DIR / "train_imputation_values.csv", index=False, encoding="utf-8-sig"
)

dictionary = pd.DataFrame([
    ("record_id", "integer", "Stable row identifier", "Do not use as predictor"),
    ("brand", "categorical", "Vehicle manufacturer", "Retained after trimming"),
    ("model", "categorical", "Vehicle model/trim", "High cardinality"),
    ("model_year", "integer", "Vehicle model year", "Validated from 1900 to 2024"),
    ("mileage", "numeric", "Accumulated mileage in miles", "Parsed from original milage text"),
    ("fuel_type", "categorical", "Fuel type", "Missing/dash/unsupported mapped to Unknown"),
    ("engine", "text", "Original engine description", "Retained for audit and parsing"),
    ("transmission", "categorical/text", "Transmission description", "Retained after trimming"),
    ("ext_col", "categorical", "Exterior colour", "Missing/dash mapped to Unknown"),
    ("int_col", "categorical", "Interior colour", "Missing/dash mapped to Unknown"),
    ("accident", "categorical", "Reported accident status", "Missing mapped to Unknown"),
    ("clean_title", "categorical", "Clean-title status", "Missing mapped to Unknown, not No"),
    ("price", "numeric", "Advertised listing price in USD", "Prediction target"),
    ("has_reported_accident", "binary", "Reported accident indicator", "Unknown left missing before train-only imputation"),
    ("has_clean_title", "binary", "Explicit clean-title indicator", "Unknown left missing before train-only imputation"),
    ("car_age_proxy", "numeric", "2024 minus model year", "Approximation because listing date is absent"),
    ("miles_per_year", "numeric", "Mileage divided by max(age, 1)", "Derived feature"),
    ("log_mileage", "numeric", "Natural log of 1 plus mileage", "Reduces right skew"),
    ("log_price", "numeric", "Natural log of 1 plus price", "Alternative target, never a predictor of price"),
    ("brand_model", "categorical", "Brand and model combined", "Use for grouped validation; encode inside folds"),
    ("horsepower", "numeric", "Horsepower parsed from engine text", "May be missing"),
    ("engine_displacement_l", "numeric", "Engine displacement in litres", "May be missing"),
    ("cylinders", "numeric", "Cylinder count parsed from engine text", "May be missing"),
    ("forced_induction", "binary", "Turbo/supercharger mentioned", "Regex-derived"),
    ("analysis_included", "boolean", "Recommended modeling inclusion", "False only for documented exclusions"),
    ("modeling_exclusion_reason", "text", "Reason for exclusion", "Blank when included"),
], columns=["variable", "type", "meaning", "treatment_or_caution"])
dictionary.to_csv(OUTPUT / "data_dictionary.csv", index=False, encoding="utf-8-sig")

missing = pd.DataFrame({
    "variable": raw.drop(columns="record_id").columns,
    "missing_count": raw.drop(columns="record_id").isna().sum().values,
    "missing_rate": raw.drop(columns="record_id").isna().mean().values,
}).sort_values(["missing_count", "variable"], ascending=[False, True])
treatments = {
    "fuel_type": "Map missing, dash, and unsupported to Unknown",
    "accident": "Map missing to Unknown; do not assume no accident",
    "clean_title": "Map missing to Unknown; do not assume title is not clean",
}
missing["treatment"] = missing.variable.map(treatments).fillna("No missing values in original data")
missing.to_csv(OUTPUT / "missing_value_report.csv", index=False, encoding="utf-8-sig")

quality = pd.DataFrame({
    "check": ["Raw rows", "Raw columns", "Exact duplicates", "Invalid price", "Invalid mileage", "Invalid year",
              "Price above $1M for review", "Mileage above 300k for review", "Excluded rows",
              "Recommended modeling rows", "Training rows", "Test rows"],
    "value": [len(raw), raw.shape[1] - 1, int(df.flag_duplicate.sum()), int(df.flag_invalid_price.sum()),
              int(df.flag_invalid_mileage.sum()), int(df.flag_invalid_year.sum()), int(df.flag_extreme_price_review.sum()),
              int(df.flag_extreme_mileage_review.sum()), int((~df.analysis_included).sum()), len(modeling), len(train), len(test)],
})
quality.to_csv(OUTPUT / "quality_summary.csv", index=False, encoding="utf-8-sig")

category_columns = ["brand", "model", "fuel_type", "transmission", "ext_col", "int_col", "accident", "clean_title", "brand_model"]
categories = pd.DataFrame({"variable": category_columns, "unique_categories": [modeling[c].nunique(dropna=False) for c in category_columns]})
categories.to_csv(OUTPUT / "category_summary.csv", index=False, encoding="utf-8-sig")

histogram(modeling.price, "Distribution of advertised used-car prices", "Advertised listing price (USD)", "01_price_distribution.png", 50, "#4472C4")
histogram(modeling.log_price, "Log-transformed price distribution", "log(1 + advertised price)", "02_log_price_distribution.png", 40, "#4472C4")
histogram(modeling.mileage, "Distribution of vehicle mileage", "Mileage (miles)", "03_mileage_distribution.png", 45, "#548235")
scatter(modeling.car_age_proxy, modeling.log_price, "Vehicle age and advertised price", "Approximate age (2024 - model year)", "log(1 + price)", "04_age_vs_log_price.png", "#4472C4")
scatter(modeling.log_mileage, modeling.log_price, "Mileage and advertised price", "log(1 + mileage)", "log(1 + price)", "05_mileage_vs_log_price.png", "#70AD47")
accident_median = modeling.groupby("accident").price.median().sort_values(ascending=False)
horizontal_bar(accident_median.index, accident_median.values, "Median advertised price by accident status", "Median price (USD)", "06_accident_median_price.png", "#A5A5A5")
top_brands = modeling.brand.value_counts().head(12).index
brand_median = modeling[modeling.brand.isin(top_brands)].groupby("brand").price.median().sort_values(ascending=False)
horizontal_bar(brand_median.index, brand_median.values, "Median price for the 12 most common brands", "Median price (USD)", "07_top_brand_median_price.png", "#5B9BD5")
missing_rate = raw.drop(columns="record_id").isna().mean().sort_values(ascending=False)
missing_rate = missing_rate[missing_rate > 0] * 100
horizontal_bar(missing_rate.index, missing_rate.values, "Missingness in the original dataset", "Missing values (%)", "08_original_missingness.png", "#ED7D31")
corr_columns = ["model_year", "car_age_proxy", "mileage", "miles_per_year", "horsepower", "engine_displacement_l", "cylinders", "price"]
heatmap(modeling[corr_columns].corr(), "09_numeric_correlation.png")

summary = {
    "source_file": str(SOURCE), "raw_rows": int(len(raw)), "raw_columns": int(raw.shape[1] - 1),
    "recommended_modeling_rows": int(len(modeling)), "excluded_rows": int((~df.analysis_included).sum()),
    "train_rows": int(len(train)), "test_rows": int(len(test)), "reference_year": REFERENCE_YEAR,
    "random_state": RANDOM_STATE, "price_mean": float(modeling.price.mean()), "price_median": float(modeling.price.median()),
    "price_min": float(modeling.price.min()), "price_max": float(modeling.price.max()),
    "mileage_mean": float(modeling.mileage.mean()), "mileage_median": float(modeling.mileage.median()),
    "model_year_min": int(modeling.model_year.min()), "model_year_max": int(modeling.model_year.max()),
    "missing_original": {key: int(value) for key, value in raw.drop(columns="record_id").isna().sum().items()},
    "train_medians": {key: float(value) for key, value in train_medians.items()},
}
(OUTPUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

workbook_payload = {
    "summary": summary,
    "quality": quality.to_dict(orient="records"),
    "missing": missing.to_dict(orient="records"),
    "categories": categories.to_dict(orient="records"),
    "dictionary": dictionary.to_dict(orient="records"),
    "sample": modeling.head(100).replace({np.nan: None}).to_dict(orient="records"),
}
(OUTPUT / "workbook_payload.json").write_text(json.dumps(workbook_payload, indent=2), encoding="utf-8")

report = f"""# Person A Data Preparation Report

## Dataset
The source contains {len(raw):,} used-car listings and {raw.shape[1] - 1} original variables. The target is the advertised listing price rather than the final transaction price.

## Data-quality findings
- Exact duplicate rows: {int(df.flag_duplicate.sum()):,}.
- Missing fuel type: {int(raw.fuel_type.isna().sum()):,}; missing accident status: {int(raw.accident.isna().sum()):,}; missing clean-title status: {int(raw.clean_title.isna().sum()):,}.
- `milage` and `price` were text fields and were parsed into numeric `mileage` and `price`.
- Dash and unsupported fuel labels were mapped to `Unknown`.
- Three listings exceed $1,000,000 and remain flagged for review. The 2005 Maserati Quattroporte at $2,954,083 remains in the full cleaned file but is excluded from the recommended modeling sample as implausible.
- Mileage above 300,000 is flagged but retained because it is possible.

## Feature engineering
`car_age_proxy`, `miles_per_year`, `log_mileage`, `log_price`, and `brand_model` were created. Horsepower, displacement, cylinder count, and forced induction were parsed from engine text when available. The age proxy uses 2024 because listing dates are unavailable.

## Split and leakage control
The recommended sample has {len(modeling):,} records. It was split into {len(train):,} training and {len(test):,} test records using a deterministic 80/20 split approximately stratified across ten price quantiles (`random_state=42`). Numeric imputation values were learned from training data only. Encoding, scaling, and further imputation must be fitted only on training data or within cross-validation folds.

## Limitations
The dataset is cross-sectional and observational. It lacks listing date, geography, seller type, maintenance history, and market conditions. Conclusions must be described as predictive associations rather than causal effects or true longitudinal depreciation.
"""
(OUTPUT / "data_preparation_report.md").write_text(report, encoding="utf-8")

readme = """# Person A deliverables

Run `person_a_cleaning_pipeline.py` with Python containing pandas, numpy, and Pillow. It rebuilds all cleaned files, fixed splits, reports, and figures.

Use `train_clean_unimputed.csv` and `test_clean_unimputed.csv` when preprocessing is inside a model pipeline. Convenience copies with train-only numeric median imputation are also provided. Do not use `record_id`, `log_price`, or `analysis_included` as predictors of `price`. Fit high-cardinality encoders and scalers within training data or cross-validation folds.
"""
(OUTPUT / "README.md").write_text(readme, encoding="utf-8")
(OUTPUT / "person_a_cleaning_pipeline.py").write_text(Path(__file__).read_text(encoding="utf-8"), encoding="utf-8")

notebook = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": ["# Used Car Data Cleaning and EDA\\n", "Person A reproducible workflow. Run the packaged pipeline to regenerate every deliverable."]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["from pathlib import Path\\n", "exec(Path('person_a_cleaning_pipeline.py').read_text(encoding='utf-8'))"]},
        {"cell_type": "markdown", "metadata": {}, "source": ["## Modeling handoff\\n", "Use the fixed train/test CSV files. Fit encoders, scalers, and any additional imputation only on training data or inside cross-validation folds."]},
    ],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
(OUTPUT / "01_data_cleaning_eda.ipynb").write_text(json.dumps(notebook, indent=2), encoding="utf-8")

print(json.dumps(summary, indent=2))
