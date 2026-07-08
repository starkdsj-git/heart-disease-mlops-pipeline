from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

logger = logging.getLogger("heart_disease_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

MODEL_PATH = Path("models/heart_disease_pipeline.pkl")
REQUEST_COUNTER = Counter("prediction_requests_total", "Total prediction requests")
REQUEST_LATENCY = Histogram("prediction_latency_seconds", "Prediction request latency")


class PatientFeatures(BaseModel):
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float


class PredictionResponse(BaseModel):
    prediction: int = Field(..., description="1 means elevated heart disease risk")
    confidence: float
    model_name: str


def load_model() -> dict[str, Any]:
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


model_bundle = load_model() if MODEL_PATH.exists() else None
app = FastAPI(title="Heart Disease Risk API", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok" if model_bundle else "model_not_loaded"}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: PatientFeatures) -> PredictionResponse:
    if model_bundle is None:
        raise RuntimeError("Model file is missing. Run scripts/train.py before serving.")
    REQUEST_COUNTER.inc()
    with REQUEST_LATENCY.time():
        payload = pd.DataFrame([features.model_dump()])
        probability = float(model_bundle["pipeline"].predict_proba(payload)[0, 1])
        prediction = int(probability >= 0.5)
    logger.info("prediction=%s confidence=%.4f", prediction, probability)
    return PredictionResponse(
        prediction=prediction,
        confidence=round(probability, 4),
        model_name=model_bundle["model_name"],
    )


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
