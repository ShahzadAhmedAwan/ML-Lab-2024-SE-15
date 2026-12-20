"""Train, evaluate, and save the production LinearRegression estimator."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml import features as F

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
CSV = ROOT / "data" / "pakistan_used_cars_clean.csv"
PREDICTION_EDGES = [4.0, 8.0, 15.0]
MIN_INTERVAL_BIN = 25
RANDOM_STATE = 42
N_SPLITS = 5


def linear_regression() -> Pipeline:
    """A single ordinary least-squares LinearRegression model with fitted preprocessing."""
    pre = ColumnTransformer([
        ("categories", OneHotEncoder(
            handle_unknown="ignore", min_frequency=5,
            drop="first", sparse_output=True,
        ), F.CATS),
        ("numbers", StandardScaler(), F.NUMS),
    ])
    return Pipeline([
        ("preprocess", pre),
        ("regression", LinearRegression()),
    ])


def fit_partition(train_df: pd.DataFrame, predict_df: pd.DataFrame):
    """Fit data-dependent feature mappings on train_df and transform both partitions."""
    vocab = F.build_vocab(train_df)
    km_median_log = F.mileage_median_log(train_df)
    x_train = F.make_features(train_df, vocab, km_median_log)
    x_predict = F.make_features(predict_df, vocab, km_median_log)
    return x_train, x_predict, vocab, km_median_log


def scores(y_lakh: np.ndarray, pred_lakh: np.ndarray) -> dict:
    y_lakh = np.asarray(y_lakh, dtype=float)
    pred_lakh = np.maximum(np.asarray(pred_lakh, dtype=float), 1e-6)
    ape = np.abs(pred_lakh - y_lakh) / y_lakh
    return {
        "n": int(len(y_lakh)),
        "mae_lakh": float(mean_absolute_error(y_lakh, pred_lakh)),
        "rmse_lakh": float(mean_squared_error(y_lakh, pred_lakh) ** 0.5),
        "r2_price": float(r2_score(y_lakh, pred_lakh)),
        "r2_log_price": float(r2_score(np.log(y_lakh), np.log(pred_lakh))),
        "median_ape": float(np.median(ape)),
        "within_20pct": float((ape <= 0.20).mean()),
        "within_3_lakh": float((np.abs(pred_lakh - y_lakh) <= 3.0).mean()),
    }


def price_band_scores(y_lakh: np.ndarray, pred_lakh: np.ndarray) -> dict:
    bands = {
        "under_5_lakh": np.asarray(y_lakh) < 5,
        "5_to_15_lakh": (np.asarray(y_lakh) >= 5) & (np.asarray(y_lakh) < 15),
        "15_to_25_lakh": (np.asarray(y_lakh) >= 15) & (np.asarray(y_lakh) < 25),
        "25_lakh_and_up": np.asarray(y_lakh) >= 25,
    }
    return {name: scores(np.asarray(y_lakh)[mask], np.asarray(pred_lakh)[mask])
            for name, mask in bands.items() if mask.any()}


def interval_table(y_log: np.ndarray, pred_log: np.ndarray) -> dict:
    """Build log-residual intervals with a global fallback for thin price bands."""
    pred_lakh = np.exp(pred_log)
    resid = np.asarray(y_log) - np.asarray(pred_log)
    global_q10, global_q90 = np.quantile(resid, [0.10, 0.90])
    q10, q90, counts = [], [], []
    for lo, hi in zip([0.0] + PREDICTION_EDGES, PREDICTION_EDGES + [np.inf]):
        mask = (pred_lakh >= lo) & (pred_lakh < hi)
        n = int(mask.sum())
        counts.append(n)
        if n >= MIN_INTERVAL_BIN:
            low, high = np.quantile(resid[mask], [0.10, 0.90])
        else:
            low, high = global_q10, global_q90
        q10.append(float(low))
        q90.append(float(high))
    return {"edges": PREDICTION_EDGES, "q10": q10, "q90": q90, "counts": counts}


def apply_interval(table: dict, pred_lakh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.searchsorted(table["edges"], pred_lakh, side="right")
    low = pred_lakh * np.exp(np.take(table["q10"], idx))
    high = pred_lakh * np.exp(np.take(table["q90"], idx))
    return low, high


def out_of_fold_predictions(df: pd.DataFrame, n_splits: int = N_SPLITS) -> np.ndarray:
    """Create validation predictions without sharing vocabularies or imputers across folds."""
    y_log = np.log(df["price_lakh"].to_numpy(dtype=float))
    predictions = np.zeros(len(df), dtype=float)
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    for train_idx, valid_idx in splitter.split(df):
        train_df, valid_df = df.iloc[train_idx], df.iloc[valid_idx]
        x_train, x_valid, _, _ = fit_partition(train_df, valid_df)
        model = linear_regression().fit(x_train, y_log[train_idx])
        predictions[valid_idx] = model.predict(x_valid)
    return predictions


def model_options(df: pd.DataFrame, vocab: dict) -> list[dict]:
    pair_set = set(vocab["pairs"])
    yearly = df.groupby(["brand", "model", "year"]).size()
    counts = df.groupby(["brand", "model"]).size()
    brands: dict[str, list[dict]] = {}
    for (brand, model), count in counts.items():
        if f"{brand}|{model}" not in pair_set:
            continue
        years = yearly.loc[(brand, model)]
        supported_years = years[years >= 3].index
        if len(supported_years) == 0:
            supported_years = years.index
        brands.setdefault(str(brand), []).append({
            "name": str(model), "n": int(count),
            "year_min": int(supported_years.min()),
            "year_max": int(supported_years.max()),
        })
    result = [
        {"name": brand, "n": sum(m["n"] for m in models),
         "models": sorted(models, key=lambda item: (-item["n"], item["name"]))}
        for brand, models in brands.items()
    ]
    return sorted(result, key=lambda item: (-item["n"], item["name"]))


def write_artifacts(art_dir: Path, bundle: dict, meta: dict, ads: pd.DataFrame) -> None:
    """Write to temporary files first; artifact IDs let startup reject mixed generations."""
    art_dir.mkdir(parents=True, exist_ok=True)
    model_tmp = art_dir / "model.joblib.tmp"
    meta_tmp = art_dir / "meta.json.tmp"
    ads_tmp = art_dir / "ads.csv.gz.tmp"
    joblib.dump(bundle, model_tmp, compress=3)
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    ads.to_csv(ads_tmp, index=False, compression="gzip")
    os.replace(model_tmp, art_dir / "model.joblib")
    os.replace(meta_tmp, art_dir / "meta.json")
    os.replace(ads_tmp, art_dir / "ads.csv.gz")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the LinearRegression car price model.")
    parser.add_argument("--csv", type=Path, default=CSV, help="Input CSV in project training schema")
    parser.add_argument("--artifacts-dir", type=Path, default=ART,
                        help="Output directory; use a distinct directory for each dataset/model")
    parser.add_argument("--dataset-name", default=None, help="Human-readable source/model name")
    parser.add_argument("--display-name", default=None, help="Label shown in the UI model selector")
    parser.add_argument("--data-note", default=None, help="Provenance shown in API and UI")
    parser.add_argument("--min-year", type=int, default=F.YEAR_MIN)
    parser.add_argument("--max-year", type=int, default=F.YEAR_MAX)
    parser.add_argument("--min-price-lakh", type=float, default=F.PRICE_MIN)
    parser.add_argument("--max-price-lakh", type=float, default=F.PRICE_MAX)
    return parser.parse_args(argv)


def main(argv=None) -> None:
    started = time.time()
    args = parse_args(argv)
    csv_path = args.csv.resolve()
    art_dir = args.artifacts_dir if args.artifacts_dir.is_absolute() else ROOT / args.artifacts_dir
    dataset_name = args.dataset_name or csv_path.stem
    raw = pd.read_csv(csv_path)
    df = F.clean_training_frame(
        raw,
        min_year=args.min_year,
        max_year=args.max_year,
        min_price_lakh=args.min_price_lakh,
        max_price_lakh=args.max_price_lakh,
    )
    if len(df) < N_SPLITS * 2:
        raise ValueError(f"Need at least {N_SPLITS * 2} valid ads; found {len(df)}")

    source_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=RANDOM_STATE,
    )
    train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    y_train = np.log(train_df["price_lakh"].to_numpy(dtype=float))
    y_test = test_df["price_lakh"].to_numpy(dtype=float)

    x_train, x_test, _, _ = fit_partition(train_df, test_df)
    holdout_model = linear_regression().fit(x_train, y_train)
    holdout_pred = np.exp(holdout_model.predict(x_test))
    holdout_metrics = scores(y_test, holdout_pred)
    holdout_bands = price_band_scores(y_test, holdout_pred)

    oof_log = out_of_fold_predictions(df)
    cv_metrics = scores(df["price_lakh"].to_numpy(dtype=float), np.exp(oof_log))

    # Calibrate the interval on out-of-fold predictions from training rows only.
    train_oof_log = out_of_fold_predictions(train_df)
    intervals = interval_table(y_train, train_oof_log)
    low, high = apply_interval(intervals, holdout_pred)
    interval_coverage = float(((y_test >= low) & (y_test <= high)).mean())

    final_vocab = F.build_vocab(df)
    km_median_log = F.mileage_median_log(df)
    x_all = F.make_features(df, final_vocab, km_median_log)
    final_model = linear_regression().fit(x_all, np.log(df["price_lakh"].to_numpy(dtype=float)))

    brands = model_options(df, final_vocab)
    cities = [
        {"value": city, "label": "Not stated / other" if city == "Unknown" else city}
        for city in sorted(final_vocab["cities"], key=lambda city: -int((df.city == city).sum()))
    ] + [{"value": "Other", "label": "Other city"}]
    fuels = sorted(df.fuel.unique().tolist())
    conditions = sorted(df.condition.unique().tolist())
    sale_types = sorted(df.sale_type.unique().tolist())
    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    artifact_id = f"{source_hash[:16]}-{trained_at}"
    ads = df[["brand", "model", "year", "price_lakh"]].copy()
    default_note = (
        "OLX Pakistan listings collected around 2020; individual listing dates are not present in the source."
        if csv_path.name == "pakistan_used_cars_clean.csv"
        else f"Training data: {dataset_name}."
    )

    meta = {
        "artifact_id": artifact_id,
        "dataset_name": dataset_name,
        "display_name": args.display_name or dataset_name.replace("_", " ").title(),
        "source_file": csv_path.name,
        "model_type": "sklearn.linear_model.LinearRegression",
        "target": "natural_log_of_price_lakh",
        "brands": brands,
        "fuels": fuels,
        "conditions": conditions,
        "sale_types": [{"value": value, "label": value.replace("/", " / ")}
                       for value in sale_types],
        "cities": cities,
        "year_range": [args.min_year, args.max_year],
        "price_range_lakh": [args.min_price_lakh, args.max_price_lakh],
        "km_range": [0, F.KM_CAP],
        "n_ads": len(df),
        "n_raw_rows": len(raw),
        "source_sha256": source_hash,
        "feature_columns": F.CATS + F.NUMS,
        "intervals": intervals,
        "metrics": {
            "holdout": holdout_metrics,
            "holdout_price_bands": holdout_bands,
            "cv5": cv_metrics,
            "interval_80_coverage_holdout": interval_coverage,
        },
        "sklearn_version": sklearn.__version__,
        "runtime_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "trained_at": trained_at,
        "data_note": args.data_note or default_note,
    }
    bundle = {
        "artifact_id": artifact_id,
        "pipeline": final_model,
        "vocab": final_vocab,
        "km_median_log": km_median_log,
    }
    write_artifacts(art_dir, bundle, meta, ads)

    print(f"Clean ads: {len(df):,} / {len(raw):,} source rows")
    print(f"Estimator: {meta['model_type']}")
    print("Holdout metrics:", json.dumps(holdout_metrics, sort_keys=True))
    print("Holdout price bands:", json.dumps(holdout_bands, sort_keys=True))
    print(f"80% interval coverage on holdout: {interval_coverage:.3f}")
    print(f"5-fold CV metrics: {json.dumps(cv_metrics, sort_keys=True)}")
    print(f"Artifacts saved to {art_dir} in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
