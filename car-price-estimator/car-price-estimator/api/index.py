import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "model.joblib"
META_PATH = ROOT_DIR / "model_meta.json"
STATIC_DIR = ROOT_DIR / "static"

app = FastAPI(title="Pakistan Used Car Price Predictor (Lab 06)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEFAULT_META = {
    "feature_columns": [
        "Age",
        "KM_k",
        "CNG",
        "Model_City IVTEC",
        "Model_Civic",
        "Model_Corolla GLI",
        "Model_Cultus VXR",
        "Model_Mehran VXR",
    ],
    "available_models": [
        "Alto",
        "City IVTEC",
        "Civic",
        "Corolla GLI",
        "Cultus VXR",
        "Mehran VXR",
    ],
    "fuel_types": ["Petrol", "CNG"],
    "year_min": 2005,
    "year_max": 2018,
    "km_min": 1000,
    "km_max": 300000,
    "age_reference_year": 2020,
    "intercept": 14.498632,
    "coefficients": {
        "Age": -0.6786,
        "KM_k": -0.011765,
        "CNG": -0.102171,
        "Model_City IVTEC": 5.212026,
        "Model_Civic": 8.933109,
        "Model_Corolla GLI": 6.830341,
        "Model_Cultus VXR": 0.257953,
        "Model_Mehran VXR": -2.97575,
    },
    "metrics": {
        "test_mae_lakh": 1.243,
        "test_rmse_lakh": 1.831,
        "test_r2": 0.897,
    },
}

try:
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
except Exception:
    meta = DEFAULT_META

feature_columns: list[str] = meta.get("feature_columns", DEFAULT_META["feature_columns"])
age_ref_year: int = int(meta.get("age_reference_year", 2020))

sklearn_model = None
pd_mod = None
try:
    import joblib
    import pandas as pd
    if MODEL_PATH.exists():
        sklearn_model = joblib.load(MODEL_PATH)
        pd_mod = pd
except Exception:
    sklearn_model = None

AllowedModel = Literal[
    "Alto",
    "City IVTEC",
    "Civic",
    "Corolla GLI",
    "Cultus VXR",
    "Mehran VXR",
]


class PredictRequest(BaseModel):
    model_name: AllowedModel = Field(..., alias="model")
    year: int = Field(..., ge=2005, le=2018)
    kms_driven: float = Field(..., ge=1000, le=300000)
    fuel: Literal["Petrol", "CNG"]


class PredictResponse(BaseModel):
    predicted_price_lakh: float
    predicted_price_pkr: int
    inputs_used: dict


@app.get("/health")
@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/meta")
@app.get("/api/meta")
def get_meta():
    return JSONResponse(content=meta)


def _run_prediction(req: PredictRequest) -> PredictResponse:
    age = age_ref_year - req.year
    km_k = req.kms_driven / 1000.0
    cng = 1 if req.fuel == "CNG" else 0

    if sklearn_model is not None and pd_mod is not None:
        row_df = pd_mod.DataFrame(
            [{"Age": age, "KM_k": km_k, "CNG": cng, "Model": req.model_name}]
        )
        encoded = pd_mod.get_dummies(row_df, columns=["Model"], drop_first=True, dtype=int)
        X_input = encoded.reindex(columns=feature_columns, fill_value=0)
        pred_lakh = float(sklearn_model.predict(X_input)[0])
    else:
        intercept = float(meta.get("intercept", DEFAULT_META["intercept"]))
        coeffs = meta.get("coefficients", DEFAULT_META["coefficients"])
        row_vec = {
            "Age": age,
            "KM_k": km_k,
            "CNG": cng,
            "Model_City IVTEC": 1 if req.model_name == "City IVTEC" else 0,
            "Model_Civic": 1 if req.model_name == "Civic" else 0,
            "Model_Corolla GLI": 1 if req.model_name == "Corolla GLI" else 0,
            "Model_Cultus VXR": 1 if req.model_name == "Cultus VXR" else 0,
            "Model_Mehran VXR": 1 if req.model_name == "Mehran VXR" else 0,
        }
        pred_lakh = intercept + sum(float(coeffs.get(k, 0.0)) * v for k, v in row_vec.items())

    pred_lakh_clamped = max(0.5, round(pred_lakh, 2))
    pred_pkr = int(round(pred_lakh_clamped * 100_000))

    return PredictResponse(
        predicted_price_lakh=pred_lakh_clamped,
        predicted_price_pkr=pred_pkr,
        inputs_used={
            "model": req.model_name,
            "year": req.year,
            "age": age,
            "kms_driven": req.kms_driven,
            "km_k": round(km_k, 2),
            "fuel": req.fuel,
        },
    )


@app.post("/predict", response_model=PredictResponse)
@app.post("/api/predict", response_model=PredictResponse)
def predict_price(req: PredictRequest):
    try:
        return _run_prediction(req)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_home():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "FastAPI Car Price Predictor running."}
