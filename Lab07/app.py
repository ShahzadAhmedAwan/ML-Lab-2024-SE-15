"""FastAPI application for the Gaari Rate web interface and prediction API."""
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from ml.features import KM_CAP
from ml.predictor import Predictor

STATIC = Path(__file__).parent / "static"
_artifacts_root = Path(os.getenv("MODEL_ARTIFACTS_ROOT", "artifacts"))
ARTIFACTS_ROOT = _artifacts_root if _artifacts_root.is_absolute() else Path(__file__).parent / _artifacts_root
origins = [origin.strip() for origin in os.getenv("CORS_ALLOW_ORIGINS", "").split(",") if origin.strip()]


def _has_artifact_set(directory: Path) -> bool:
    return any((directory / name).exists() for name in ("model.joblib", "meta.json", "ads.csv.gz"))


def load_model_registry() -> tuple[dict[str, Predictor], str]:
    directories = sorted(
        (directory for directory in ARTIFACTS_ROOT.iterdir()
         if directory.is_dir() and _has_artifact_set(directory)),
        key=lambda directory: directory.name,
    ) if ARTIFACTS_ROOT.exists() else []
    if not directories and _has_artifact_set(ARTIFACTS_ROOT):
        directories = [ARTIFACTS_ROOT]
    if not directories:
        raise RuntimeError(f"No trained model artifacts found under {ARTIFACTS_ROOT}.")

    predictors = {}
    for directory in directories:
        model_id = directory.name
        predictor = Predictor(directory, model_id=model_id)
        if model_id in predictors:
            raise RuntimeError(f"Duplicate model ID {model_id!r} in {ARTIFACTS_ROOT}.")
        predictors[model_id] = predictor

    preferred = os.getenv("DEFAULT_MODEL_ID", "olx_2020")
    default_id = preferred if preferred in predictors else next(iter(predictors))
    return predictors, default_id


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load each named model once at startup; the UI chooses between these instances.
    app.state.predictors, app.state.default_model_id = load_model_registry()
    yield


app = FastAPI(
    title="Gaari Rate API",
    description=(
        "Estimate used-car asking prices in lakh PKR from the configured training dataset. "
        "Use GET /api/options to see supported values and model evaluation details."
    ),
    version="3.2.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["Content-Type"],
)


class CarIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    brand: str = Field(..., min_length=1, max_length=80, examples=["Honda"])
    model: str = Field(..., min_length=1, max_length=100, examples=["Civic EXi"])
    # The selected artifact enforces its narrower supported year range in Predictor.validate().
    year: int = Field(..., ge=1800, le=2100, examples=[2014])
    km: Optional[int] = Field(None, ge=0, le=KM_CAP, description="Kilometres driven; leave out if unknown")
    fuel: Optional[str] = Field(None, min_length=1, max_length=40)
    condition: Optional[str] = Field(None, min_length=1, max_length=40)
    city: Optional[str] = Field(None, min_length=1, max_length=80)
    sale_type: Optional[str] = Field(None, min_length=1, max_length=60)


@app.get("/api/health", tags=["meta"])
def health(request: Request):
    predictors: dict[str, Predictor] = request.app.state.predictors
    active = predictors[request.app.state.default_model_id]
    return {
        "status": "ok",
        "default_model_id": request.app.state.default_model_id,
        "available_models": list(predictors),
        "trained_at": active.meta["trained_at"],
        "model_type": active.meta["model_type"],
        "dataset_name": active.meta.get("dataset_name", active.model_id),
        "artifact_id": active.meta["artifact_id"],
        "ads_used": active.meta["n_ads"],
    }


def get_predictor(request: Request, model_id: Optional[str] = None) -> Predictor:
    selected_id = model_id or request.app.state.default_model_id
    try:
        return request.app.state.predictors[selected_id]
    except KeyError as exc:
        available = ", ".join(sorted(request.app.state.predictors))
        raise HTTPException(status_code=404, detail=f"Unknown model_id '{selected_id}'. Available models: {available}.") from exc


@app.get("/api/models", tags=["meta"])
def models(request: Request):
    """List trained models available to the browser model selector."""
    predictors: dict[str, Predictor] = request.app.state.predictors
    return {
        "default_model_id": request.app.state.default_model_id,
        "models": [
            {
                "id": model_id,
                "name": predictor.meta.get(
                    "display_name",
                    predictor.meta.get("dataset_name", model_id).replace("_", " ").title(),
                ),
                "data_note": predictor.meta["data_note"],
                "n_ads": predictor.meta["n_ads"],
                "year_range": predictor.meta["year_range"],
            }
            for model_id, predictor in predictors.items()
        ],
    }


@app.get("/api/options", tags=["meta"])
def options(request: Request, model_id: Optional[str] = None):
    """Return supported form values and held-out evaluation metrics."""
    return get_predictor(request, model_id).options()


@app.post("/api/predict", tags=["predict"])
def predict(car: CarIn, request: Request, model_id: Optional[str] = None):
    """Return an estimate, calibrated range, broad comparable listings and year curve."""
    try:
        return get_predictor(request, model_id).predict(car.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


app.mount("/", StaticFiles(directory=STATIC), name="static")
