"""Data validation and feature engineering shared by training and serving."""
import numpy as np
import pandas as pd

CATS = ["Brand", "Brand_Model", "Model_Year", "Fuel", "City", "Cond", "Trans"]
NUMS = ["Year", "Year_sq", "KM_log", "KM_log_sq", "KM_missing"]
YEAR_MIN, YEAR_MAX = 1990, 2018
PRICE_MIN, PRICE_MAX = 0.5, 150.0  # lakh PKR; excludes placeholders and extreme tail values
KM_CAP = 500_000
MIN_PAIR_ADS = 10
MIN_CITY_ADS = 30
MIN_MODEL_YEAR_ADS = 5

RENAME = {
    "Brand": "brand", "Model": "model", "Year": "year", "KMs Driven": "km",
    "Fuel": "fuel", "Condition": "condition", "Registered City": "city",
    "Transaction Type": "sale_type", "Price_lakh": "price_lakh",
}
TEXT_COLUMNS = ["brand", "model", "fuel", "condition", "city", "sale_type"]


def clean_training_frame(
    raw: pd.DataFrame,
    *,
    min_year: int = YEAR_MIN,
    max_year: int = YEAR_MAX,
    min_price_lakh: float = PRICE_MIN,
    max_price_lakh: float = PRICE_MAX,
) -> pd.DataFrame:
    """Validate source columns, normalize labels, and remove unusable target rows."""
    missing = sorted(set(RENAME) - set(raw.columns))
    if missing:
        raise ValueError(f"Training data is missing required columns: {', '.join(missing)}")

    source = raw.copy()
    if "Price" in source.columns:
        pkr = pd.to_numeric(source["Price"], errors="coerce")
        lakh = pd.to_numeric(source["Price_lakh"], errors="coerce")
        mismatch = pkr.notna() & lakh.notna() & ((pkr / 100_000 - lakh).abs() > 0.011)
        if mismatch.any():
            raise ValueError(f"Found {int(mismatch.sum())} rows where Price and Price_lakh disagree")

    df = source.drop_duplicates().rename(columns=RENAME)
    df = df[list(RENAME.values())].copy()
    for col in TEXT_COLUMNS:
        value = df[col].astype("string").str.strip()
        df[col] = value.mask(value.isna() | value.eq(""), "Unknown").astype(str)

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["price_lakh"] = pd.to_numeric(df["price_lakh"], errors="coerce")
    df["km"] = pd.to_numeric(df["km"], errors="coerce")
    df.loc[df["km"] < 0, "km"] = np.nan
    valid = (
        df["price_lakh"].between(min_price_lakh, max_price_lakh)
        & df["year"].between(min_year, max_year)
        & df["brand"].ne("Unknown")
        & df["model"].ne("Unknown")
    )
    df = df.loc[valid].copy()
    df["year"] = df["year"].astype(int)
    # Normalize before the second de-duplication so whitespace-only variants collapse.
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def build_vocab(df: pd.DataFrame) -> dict:
    """Learn rare-category groupings from the supplied training partition only."""
    pair_n = df.groupby(["brand", "model"], dropna=False).size()
    pair_year_n = df.groupby(["brand", "model", "year"], dropna=False).size()
    city_n = df["city"].value_counts()
    return {
        "brands": sorted(df["brand"].unique().astype(str).tolist()),
        "pairs": sorted(f"{b}|{m}" for (b, m), n in pair_n.items() if n >= MIN_PAIR_ADS),
        "model_years": sorted(
            f"{b}|{m}|{int(y)}" for (b, m, y), n in pair_year_n.items()
            if n >= MIN_MODEL_YEAR_ADS
        ),
        "cities": sorted(city_n[city_n >= MIN_CITY_ADS].index.astype(str)),
    }


def mileage_median_log(df: pd.DataFrame) -> float:
    km = pd.to_numeric(df["km"], errors="coerce").clip(lower=0, upper=KM_CAP)
    value = np.log1p(km).median()
    return float(value) if pd.notna(value) else float(np.log1p(0))


def make_features(df: pd.DataFrame, vocab: dict, km_median_log: float) -> pd.DataFrame:
    """Build a stable feature table. Categories absent from training use explicit fallbacks."""
    brands = set(vocab.get("brands", []))
    pairs = set(vocab["pairs"])
    model_years = set(vocab.get("model_years", []))
    cities = set(vocab["cities"])
    brand = df["brand"].astype(str).str.strip()
    model = df["model"].astype(str).str.strip()
    key = brand + "|" + model
    mapped_brand = brand.where(brand.isin(brands), "Other_Brand")
    year = pd.to_numeric(df["year"], errors="coerce").fillna(YEAR_MIN).astype(int)
    model_year_key = key + "|" + year.astype(str)
    km = pd.to_numeric(df["km"], errors="coerce").clip(lower=0, upper=KM_CAP)
    km_log = np.log1p(km).fillna(km_median_log)

    out = pd.DataFrame({
        "Brand": mapped_brand.values,
        "Brand_Model": np.where(key.isin(pairs), mapped_brand + " | " + model, "Rare"),
        "Model_Year": np.where(model_year_key.isin(model_years), model_year_key, "Rare_Year"),
        "Fuel": df["fuel"].astype(str).str.strip().values,
        "City": np.where(df["city"].astype(str).isin(cities), df["city"].astype(str), "Other"),
        "Cond": df["condition"].astype(str).str.strip().values,
        "Trans": df["sale_type"].astype(str).str.strip().values,
        "Year": year.to_numpy(dtype=float),
        "Year_sq": np.square(year.to_numpy(dtype=float)),
        "KM_log": km_log.to_numpy(dtype=float),
        "KM_log_sq": np.square(km_log.to_numpy(dtype=float)),
        "KM_missing": km.isna().astype(int).to_numpy(),
    })
    return out[CATS + NUMS]
