"""Model registry and selection used by the API routes."""
import os
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, Request

from ml.predictor import Predictor


ROOT = Path(__file__).resolve().parents[1]
_configured_root = Path(os.getenv("MODEL_ARTIFACTS_ROOT", "artifacts"))
ARTIFACTS_ROOT = _configured_root if _configured_root.is_absolute() else ROOT / _configured_root


def _is_complete_bundle(directory: Path) -> bool:
    return all((directory / name).is_file()
               for name in ("model.joblib", "meta.json", "ads.csv.gz"))


def load_models() -> tuple[dict[str, Predictor], str]:
    """Load each complete model bundle once when the API starts."""
    directories = sorted(
        (path for path in ARTIFACTS_ROOT.iterdir()
         if path.is_dir() and _is_complete_bundle(path)),
        key=lambda path: path.name,
    ) if ARTIFACTS_ROOT.exists() else []
    if not directories and _is_complete_bundle(ARTIFACTS_ROOT):
        directories = [ARTIFACTS_ROOT]
    if not directories:
        raise RuntimeError(f"No complete trained model artifacts found under {ARTIFACTS_ROOT}.")

    models = {directory.name: Predictor(directory, model_id=directory.name)
              for directory in directories}
    preferred = os.getenv("DEFAULT_MODEL_ID", "olx_2020")
    default_id = preferred if preferred in models else next(iter(models))
    return models, default_id


def select_model(request: Request, model_id: Optional[str] = None) -> Predictor:
    """Select a loaded model or return an HTTP 404 for an unknown ID."""
    selected = model_id or request.app.state.default_model_id
    try:
        return request.app.state.predictors[selected]
    except KeyError as exc:
        available = ", ".join(sorted(request.app.state.predictors))
        raise HTTPException(
            status_code=404,
            detail=f"Unknown model_id '{selected}'. Available models: {available}.",
        ) from exc
