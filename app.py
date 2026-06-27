"""
app.py
------
FastAPI fraud detection server with Prometheus metrics.

Usage:
  uvicorn app:app --reload
"""

import time
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, Gauge, make_asgi_app

# ── Load model ─────────────────────────────────────────────────────────────────
model = joblib.load("model/fraud_model.pkl")

FEATURE_COLS = [
    "amt",
    "hour", "dayofweek", "month",
    "age",
    "distance",
    "city_pop",
    "unix_time",
    "lat", "long", "merch_lat", "merch_long",
    "category_enc", "gender_enc", "state_enc",
]

# ── Prometheus metrics ─────────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "prediction_requests_total",
    "Total number of prediction requests"
)

FRAUD_COUNT = Counter(
    "fraud_predictions_total",
    "Total number of transactions predicted as fraud"
)

CONFIDENCE = Gauge(
    "prediction_confidence",
    "Confidence score of the latest prediction"
)

LATENCY = Histogram(
    "prediction_latency_seconds",
    "Prediction latency in seconds",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
)

CONFIDENCE_HIST = Histogram(
    "prediction_confidence_distribution",
    "Distribution of prediction confidence scores",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)

# ── App ────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Fraud Detection API")

# Mount Prometheus metrics at /metrics
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


# ── Request schema ─────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    amt: float
    hour: int
    dayofweek: int
    month: int
    age: int
    distance: float
    city_pop: int
    unix_time: int
    lat: float
    long: float
    merch_lat: float
    merch_long: float
    category_enc: int
    gender_enc: int
    state_enc: int


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "ok", "message": "Fraud Detection API is running"}


@app.post("/predict")
def predict(req: PredictRequest):
    start = time.time()

    try:
        features = np.array([[
            req.amt, req.hour, req.dayofweek, req.month,
            req.age, req.distance, req.city_pop, req.unix_time,
            req.lat, req.long, req.merch_lat, req.merch_long,
            req.category_enc, req.gender_enc, req.state_enc,
        ]])

        probability = float(model.predict_proba(features)[0][1])
        prediction  = int(probability > 0.5)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency = time.time() - start

    # ── Update metrics ─────────────────────────────────────────────────────────
    REQUEST_COUNT.inc()
    LATENCY.observe(latency)
    CONFIDENCE.set(probability)
    CONFIDENCE_HIST.observe(probability)
    if prediction == 1:
        FRAUD_COUNT.inc()

    return {
        "prediction":  prediction,
        "label":       "FRAUD" if prediction == 1 else "NORMAL",
        "confidence":  probability,
        "latency_ms":  round(latency * 1000, 2),
    }


@app.get("/health")
def health():
    return {"status": "healthy"}
    