import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
META_PATH = ROOT_DIR / "model_meta.json"

app = FastAPI(title="Car Price Estimator (Lab 06)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEFAULT_META = {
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
    "metrics": {"test_mae_lakh": 1.243, "test_rmse_lakh": 1.831, "test_r2": 0.897},
}

try:
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
except Exception:
    meta = DEFAULT_META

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
def health():
    return {"status": "ok"}


@app.get("/api/health")
def api_health():
    return {"status": "ok"}


@app.get("/api/meta")
def get_meta():
    return JSONResponse(content=meta)


@app.post("/api/predict", response_model=PredictResponse)
def predict_price(req: PredictRequest):
    try:
        age_ref_year = int(meta.get("age_reference_year", 2020))
        age = age_ref_year - req.year
        km_k = req.kms_driven / 1000.0
        cng = 1 if req.fuel == "CNG" else 0

        coeffs = meta.get("coefficients", DEFAULT_META["coefficients"])
        intercept = float(meta.get("intercept", DEFAULT_META["intercept"]))

        features = {
            "Age": age,
            "KM_k": km_k,
            "CNG": cng,
            "Model_City IVTEC": 1 if req.model_name == "City IVTEC" else 0,
            "Model_Civic": 1 if req.model_name == "Civic" else 0,
            "Model_Corolla GLI": 1 if req.model_name == "Corolla GLI" else 0,
            "Model_Cultus VXR": 1 if req.model_name == "Cultus VXR" else 0,
            "Model_Mehran VXR": 1 if req.model_name == "Mehran VXR" else 0,
        }

        pred_lakh = intercept + sum(float(coeffs.get(col, 0.0)) * val for col, val in features.items())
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
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
