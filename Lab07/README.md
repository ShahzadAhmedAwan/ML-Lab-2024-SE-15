<p align="center">
  <a href="https://gaari-rate.vercel.app/"><img src="https://img.shields.io/badge/LIVE_DEMO-OPEN-167452?style=for-the-badge" alt="Open live Gaari Rate demo"></a>
  <img src="https://img.shields.io/badge/PYTHON-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.14">
  <img src="https://img.shields.io/badge/FASTAPI-API-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/SCIKIT--LEARN-MACHINE_LEARNING-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn machine learning">
  <img src="https://img.shields.io/badge/VERCEL-DEPLOYMENT-000000?style=for-the-badge&logo=vercel&logoColor=white" alt="Deployed on Vercel">
</p>

<h1 align="center">Gaari Rate</h1>

<p align="center">
  <strong>Used-car price estimates for Pakistan</strong><br>
  Lab 07: saved models, FastAPI prediction server, responsive frontend, and Vercel deployment.
</p>

## Lab objectives

| Lab requirement | Gaari Rate implementation |
| --- | --- |
| **Save the Lab 6 model** | Trained scikit-learn model bundles are saved with Joblib under `artifacts/`. |
| **Create a FastAPI server** | FastAPI loads the saved bundles, validates car inputs, and returns predictions. |
| **Build a frontend** | HTML, CSS, and JavaScript provide a responsive form and display model results. |
| **Deploy the application** | Vercel hosts the frontend and FastAPI app. |
| **Submit the code and URL** | Source code and model artifacts are included in this project; the live URL is below. |

## Project overview

| Project item | Details |
| --- | --- |
| **Use case** | Estimate used-car asking prices in Pakistan |
| **Data models** | OLX Pakistan 2020 and PakWheels 2026 |
| **Estimator** | scikit-learn `LinearRegression` pipeline |
| **Output** | Estimated PKR value, typical range, and available listing comparisons |
| **Live project** | [gaari-rate.vercel.app](https://gaari-rate.vercel.app/) |

### Main features

- Switch between the available listings datasets.
- Load valid brands, models, years, and form options for each dataset.
- Request a prediction with **Get estimate**; changing fields alone does not send a prediction.
- Estimate a car’s price in lakh/crore PKR.
- Expand market details to view comparable listings and the model-year trend when available.

## Technology stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| Runtime | Python 3.14 | Training, inference, and API |
| Machine learning | scikit-learn | Feature pipeline and regression estimator |
| Model storage | Joblib | Save and load fitted model bundles |
| Data processing | Pandas, NumPy | Clean listing data and prepare model inputs |
| API | FastAPI, Pydantic, Uvicorn | HTTP routes, input validation, and serving |
| Frontend | HTML, CSS, JavaScript | Form, responsive layout, and result rendering |
| Hosting | Vercel | Production deployment |

## Prediction workflow

1. **Prepare data** — `ml/features.py` validates listing columns, cleans records, and builds features.
2. **Train and evaluate** — `ml/train.py` fits the scikit-learn pipeline and evaluates it with a holdout set and five-fold cross-validation.
3. **Save the model** — Joblib and JSON save the estimator and metadata; `ads.csv.gz` keeps the listing data used for market comparisons.
4. **Load the API** — FastAPI loads complete bundles at startup. Normal app use does not retrain the model.
5. **Return the estimate** — after the user selects **Get estimate**, the frontend posts car details to `/api/predict` and renders the response.

## Project structure

```text
.
├── api/
│   ├── main.py          Modular FastAPI entry point and routes
│   ├── schemas.py       Prediction request validation
│   └── service.py       Model loading and selection
├── artifacts/
│   ├── olx_2020/
│   │   ├── model.joblib
│   │   ├── meta.json
│   │   └── ads.csv.gz
│   └── pakwheels_2026/
│       ├── model.joblib
│       ├── meta.json
│       └── ads.csv.gz
├── data/
│   ├── pakistan_used_cars_clean.csv
│   └── pakwheels_used_cars_2026_project_schema_cleaned.csv
├── ml/
│   ├── features.py      Data cleanup and feature engineering
│   ├── predictor.py     Artifact validation and inference
│   └── train.py         Training, evaluation, and artifact saving
├── static/
│   ├── index.html       Browser interface
│   ├── styles.css       Responsive styles
│   ├── app.js           Form and API behavior
│   └── favicon.svg      Gaari Rate favicon
├── app.py               Vercel FastAPI entry point
├── requirements.txt    Python dependencies
└── .python-version     Python runtime version
```

## Run locally

From the project root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn api.main:app --reload
```

| Local resource | URL |
| --- | --- |
| App | [http://localhost:8000](http://localhost:8000) |
| Interactive API documentation | [http://localhost:8000/docs](http://localhost:8000/docs) |

`api.main:app` is the modular local entry point. The root `app.py` entry point serves the same application and is used on Vercel.

## Train and save the model

The included bundles are ready to use. To regenerate them, run the corresponding command from the project root:

```powershell
python -m ml.train `
  --csv data/pakistan_used_cars_clean.csv `
  --artifacts-dir artifacts/olx_2020

python -m ml.train `
  --csv data/pakwheels_used_cars_2026_project_schema_cleaned.csv `
  --artifacts-dir artifacts/pakwheels_2026
```

| Artifact file | Contents |
| --- | --- |
| `model.joblib` | Fitted feature and regression pipeline |
| `meta.json` | Dataset, runtime, artifact, and evaluation metadata |
| `ads.csv.gz` | Listing records for market comparisons |

## API reference

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | API status and active model |
| `GET` | `/api/models` | Available model bundles |
| `GET` | `/api/options?model_id=olx_2020` | Valid form options for a model |
| `POST` | `/api/predict?model_id=olx_2020` | Price estimate and supporting details |
| `GET` | `/docs` | Interactive Swagger documentation |

Set `model_id=pakwheels_2026` to select the PakWheels bundle. Use `/api/options` to get valid input values for either dataset.

## Vercel deployment

- **Entry point:** root `app.py`, exporting the FastAPI instance as `app`.
- **Dependencies:** installed from `requirements.txt`.
- **Python version:** selected by `.python-version`.
- **Model files:** loaded from the committed `artifacts/` folders at startup.
- **After deployment:** check `/`, `/api/health`, `/api/models`, and `/docs`.

| Optional environment variable | Purpose |
| --- | --- |
| `DEFAULT_MODEL_ID` | Select the default model bundle |
| `MODEL_ARTIFACTS_ROOT` | Set a different artifact root |
| `CORS_ALLOW_ORIGINS` | Allow specified cross-origin requests |

See [Vercel’s FastAPI deployment guide](https://vercel.com/docs/frameworks/backend/fastapi) for runtime and deployment details.

## Live application

**Project URL:** [https://gaari-rate.vercel.app/](https://gaari-rate.vercel.app/)
