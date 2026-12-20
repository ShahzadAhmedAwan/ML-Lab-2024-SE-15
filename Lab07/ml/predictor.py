"""Loads a versioned LinearRegression artifact and builds estimate responses."""
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression

from ml import features as F

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"


class Predictor:
    def __init__(self, art_dir: Path = ART, model_id: str | None = None):
        self.model_id = model_id or art_dir.name
        required = [art_dir / name for name in ("model.joblib", "meta.json", "ads.csv.gz")]
        missing = [path.name for path in required if not path.is_file()]
        if missing:
            raise RuntimeError(
                f"Model artifacts are incomplete ({', '.join(missing)}). Train the selected dataset before starting the API."
            )
        bundle = joblib.load(art_dir / "model.joblib")
        self.meta = json.loads((art_dir / "meta.json").read_text(encoding="utf-8"))
        if bundle.get("artifact_id") != self.meta.get("artifact_id"):
            raise RuntimeError("Model and metadata artifacts are from different training runs; retrain the model.")
        expected_model = "sklearn.linear_model.LinearRegression"
        if self.meta.get("model_type") != expected_model:
            raise RuntimeError(f"Expected {expected_model}; found {self.meta.get('model_type')!r}.")
        if self.meta.get("sklearn_version") != sklearn.__version__:
            raise RuntimeError(
                "The installed scikit-learn version does not match the model artifact "
                f"({sklearn.__version__} installed, {self.meta.get('sklearn_version')} trained). Rebuild the artifact."
            )
        trained_versions = self.meta.get("runtime_versions", {})
        installed_versions = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        }
        required_versions = ("numpy", "pandas", "scikit_learn", "joblib")
        trained_python = str(trained_versions.get("python", "")).split(".")[:2]
        installed_python = platform.python_version().split(".")[:2]
        python_minor_mismatch = bool(trained_python and trained_python != installed_python)
        library_mismatch = bool(trained_versions) and any(
            trained_versions.get(key) != installed_versions[key] for key in required_versions
        )
        if python_minor_mismatch or library_mismatch:
            differing = [key for key, version in installed_versions.items()
                         if key in required_versions and trained_versions.get(key) != version]
            if python_minor_mismatch:
                differing.insert(0,
                                 f"Python: trained {trained_versions.get('python')}, installed {installed_versions['python']}")
            details = ", ".join(
                key if key.startswith("Python:") else
                f"{key}: trained {trained_versions.get(key)}, installed {installed_versions[key]}"
                for key in differing
            )
            raise RuntimeError(f"Runtime does not match model artifact versions ({details}). Rebuild the artifact.")
        self.pipe, self.vocab, self.km_med = bundle["pipeline"], bundle["vocab"], bundle["km_median_log"]
        estimator = self.pipe.named_steps.get("regression")
        if not isinstance(estimator, LinearRegression):
            raise RuntimeError("The loaded artifact does not contain the required LinearRegression estimator.")
        self.ads = pd.read_csv(art_dir / "ads.csv.gz")
        if len(self.ads) != self.meta.get("n_ads"):
            raise RuntimeError("Comparable listings do not match the model metadata; retrain the model.")
        self.models_by_brand = {b["name"]: {m["name"] for m in b["models"]} for b in self.meta["brands"]}
        self.span = {(b["name"], m["name"]): (m["year_min"], m["year_max"])
                     for b in self.meta["brands"] for m in b["models"]}
        self.cities = {c["value"] for c in self.meta["cities"]}
        self.sale_types = {s["value"] for s in self.meta["sale_types"]}
        self.defaults = {
            "fuel": self._choose_default(self.meta["fuels"], "Petrol"),
            "condition": self._choose_default(self.meta["conditions"], "Used"),
            "city": self._choose_default(sorted(self.cities), "Karachi"),
            "sale_type": self._choose_default(sorted(self.sale_types), "Cash"),
        }

    @staticmethod
    def _choose_default(values: list[str], preferred: str) -> str:
        return preferred if preferred in values else values[0]

    # ---------------------------------------------------------------- helpers
    def options(self) -> dict:
        m = self.meta
        keys = ("brands", "fuels", "conditions", "sale_types", "cities", "year_range",
                "km_range", "n_ads", "data_note")
        out = {k: m[k] for k in keys}
        out["model_id"] = self.model_id
        out["dataset_name"] = m.get("dataset_name", self.model_id)
        out["display_name"] = m.get("display_name", m.get("dataset_name", self.model_id).replace("_", " ").title())
        out["defaults"] = self.defaults.copy()
        h = m["metrics"]["holdout"]
        out["accuracy"] = {"median_error_pct": round(h["median_ape"] * 100, 1),
                           "within_20pct": round(h["within_20pct"] * 100),
                           "within_3_lakh_pct": round(h["within_3_lakh"] * 100),
                           "interval_coverage": round(m["metrics"]["interval_80_coverage_holdout"] * 100),
                           "price_bands": m["metrics"]["holdout_price_bands"]}
        return out

    def validate(self, car: dict) -> None:
        if car["brand"] not in self.models_by_brand:
            raise ValueError(f"Unknown brand '{car['brand']}'. Use /api/options for valid brands.")
        if car["model"] not in self.models_by_brand[car["brand"]]:
            raise ValueError(f"'{car['model']}' is not a known {car['brand']} model. Use /api/options.")
        lo, hi = self.meta["year_range"]
        if not lo <= int(car["year"]) <= hi:
            raise ValueError(f"Year must be between {lo} and {hi}.")
        if car["fuel"] not in self.meta["fuels"]:
            raise ValueError(f"Fuel must be one of {self.meta['fuels']}.")
        if car["condition"] not in self.meta["conditions"]:
            raise ValueError(f"Condition must be one of {self.meta['conditions']}.")
        if car["city"] not in self.cities:
            raise ValueError("Unknown city. Use /api/options for valid cities.")
        if car["sale_type"] not in self.sale_types:
            raise ValueError(f"Sale type must be one of {sorted(self.sale_types)}.")

    def _price(self, rows: list) -> np.ndarray:
        df = pd.DataFrame(rows)
        X = F.make_features(df, self.vocab, self.km_med)
        return np.exp(self.pipe.predict(X))

    def _interval(self, lakh: float):
        t = self.meta["intervals"]
        i = int(np.searchsorted(t["edges"], lakh, side="right"))
        return float(lakh * np.exp(t["q10"][i])), float(lakh * np.exp(t["q90"][i]))

    def _comps(self, brand: str, model: str, year: int):
        a = self.ads[(self.ads.brand == brand) & (self.ads.model == model)]
        near = a[(a.year - year).abs() <= 2]
        scope, sample = (f"{year - 2}–{year + 2}", near) if len(near) >= 5 else ("all years", a)
        if len(sample) < 5:
            return None
        p = sample.price_lakh
        return {"n": int(len(sample)), "scope": scope, "median_lakh": round(float(p.median()), 2),
                "p25_lakh": round(float(p.quantile(.25)), 2), "p75_lakh": round(float(p.quantile(.75)), 2)}

    # ---------------------------------------------------------------- main entry
    def predict(self, car: dict) -> dict:
        car = {**self.defaults, **car}
        car = {key: self.defaults.get(key, value) if value is None else value
               for key, value in car.items()}
        self.validate(car)
        km = car.get("km")
        smin, smax = self.span[(car["brand"], car["model"])]
        year_min, year_max = self.meta["year_range"]
        years = [y for y in range(year_min, year_max + 1)
                 if smin <= y <= smax and y != car["year"]]  # no extrapolated curve
        prices = self._price([{**car, "km": km, "year": y} for y in years] + [{**car, "km": km}])
        lakh = float(prices[-1])                                # last one = the car itself
        lo, hi = self._interval(lakh)
        curve = dict(zip(years, map(float, prices[:-1]))); curve[car["year"]] = lakh
        comps = self._comps(car["brand"], car["model"], car["year"])
        warning = None
        if not smin <= car["year"] <= smax or (comps and comps["scope"] == "all years"):
            warning = (f"We have very few {car['brand']} {car['model']} ads from {car['year']} "
                       f"(listings span {smin}–{smax}), so treat this estimate with extra caution.")
        return {
            "price_lakh": round(lakh, 2),
            "price_pkr": int(round(lakh * 100_000, -3)),
            "low_lakh": round(lo, 2), "high_lakh": round(hi, 2),
            "interval_note": (
                "An estimated range calibrated to cover about 80% of held-out listing prices overall; "
                "coverage varies by price range."
            ),
            "similar_ads": comps, "warning": warning,
            "value_by_year": [{"year": y, "price_lakh": round(curve[y], 2)} for y in sorted(curve)],
            "km_provided": km is not None,
            "model_type": self.meta["model_type"],
            "model_id": self.model_id,
            "data_note": self.meta["data_note"],
        }
