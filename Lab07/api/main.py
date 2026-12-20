"""FastAPI entrypoint for the Gaari Rate API and browser interface."""
from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import CarIn
from api.service import load_models, select_model


ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "static"
CORS_ORIGINS = [origin.strip() for origin in os.getenv("CORS_ALLOW_ORIGINS", "").split(",")
                if origin.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictors, app.state.default_model_id = load_models()
    yield


app = FastAPI(
    title="Gaari Rate API",
    description=(
        "Estimate used-car asking prices in lakh PKR from the configured training dataset. "
        "Use GET /api/options to see supported values and evaluation details."
    ),
    version="3.2.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware, allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"], allow_headers=["Content-Type"],
)


@app.get("/api/health", tags=["meta"])
def health(request: Request):
    models = request.app.state.predictors
    active = models[request.app.state.default_model_id]
    return {
        "status": "ok",
        "default_model_id": request.app.state.default_model_id,
        "available_models": list(models),
        "trained_at": active.meta["trained_at"],
        "model_type": active.meta["model_type"],
        "dataset_name": active.meta.get("dataset_name", active.model_id),
        "artifact_id": active.meta["artifact_id"],
        "ads_used": active.meta["n_ads"],
    }


@app.get("/api/models", tags=["meta"])
def models(request: Request):
    """List trained models available to the browser's model selector."""
    predictors = request.app.state.predictors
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
    return select_model(request, model_id).options()


@app.post("/api/predict", tags=["predict"])
def predict(car: CarIn, request: Request, model_id: Optional[str] = None):
    """Return an estimate, calibrated range, comparable listings, and year curve."""
    try:
        return select_model(request, model_id).predict(car.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/", StaticFiles(directory=STATIC_DIR), name="static")
