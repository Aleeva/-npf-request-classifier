
import os
import time
from contextlib import asynccontextmanager

import mlflow
import pandas as pd

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel

from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

from app.input_validation import validate_input


TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MODEL_NAME = "npf-request-classifier"

MODEL_URI = f"models:/{MODEL_NAME}@champion"


LABEL_NAMES = {
    "ops": "Обязательное пенсионное страхование",
    "pds": "Программа долгосрочных сбережений",
    "payments": "Пенсионные выплаты",
    "termination": "Расторжение договора",
    "personal_data": "Изменение персональных данных",
}


# Метрики мониторинга

REQUEST_COUNT = Counter(
    "npf_requests_total",
    "Total prediction requests",
    ["status"]
)

PREDICTION_COUNT = Counter(
    "npf_predictions_total",
    "Predictions by category",
    ["label"]
)

REQUEST_LATENCY = Histogram(
    "npf_request_duration_seconds",
    "Prediction request duration"
)


# Схемы входных и выходных данных

class PredictionRequest(BaseModel):
    text: str


class PredictionResponse(BaseModel):
    label: str
    category: str
    model_version: str
    latency_ms: float


# Загрузка модели при запуске сервиса

@asynccontextmanager
async def lifespan(app: FastAPI):

    mlflow.set_tracking_uri(TRACKING_URI)

    client = mlflow.tracking.MlflowClient()

    version = client.get_model_version_by_alias(
        MODEL_NAME,
        "champion"
    )

    app.state.model_version = str(version.version)

    app.state.model = mlflow.pyfunc.load_model(
        f"models:/{MODEL_NAME}/{version.version}"
    )

    print(
        f"Model version {version.version} loaded"
    )

    yield

    app.state.model = None


app = FastAPI(
    title="NPF Request Classifier",
    description=(
        "Сервис автоматической классификации "
        "обращений клиентов НПФ"
    ),
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
def root():

    return {
        "service": "NPF Request Classifier",
        "status": "running",
        "model_version": app.state.model_version,
        "categories": LABEL_NAMES
    }


@app.get("/health")
def health():

    if app.state.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is unavailable"
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_version": app.state.model_version
    }


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

    start_time = time.perf_counter()

    try:

        is_valid, error = validate_input(
            request.text
        )

        if not is_valid:

            REQUEST_COUNT.labels(
                status="invalid"
            ).inc()

            raise HTTPException(
                status_code=422,
                detail=error
            )

        model_input = pd.DataFrame({
            "text": [request.text.strip()]
        })

        prediction = app.state.model.predict(
            model_input
        )

        label = str(prediction[0])

        REQUEST_COUNT.labels(
            status="success"
        ).inc()

        PREDICTION_COUNT.labels(
            label=label
        ).inc()

        latency = (
            time.perf_counter() - start_time
        ) * 1000

        return PredictionResponse(
            label=label,
            category=LABEL_NAMES.get(label, label),
            model_version=app.state.model_version,
            latency_ms=round(latency, 3)
        )

    except HTTPException:
        raise

    except Exception as error:

        REQUEST_COUNT.labels(
            status="error"
        ).inc()

        print(f"Prediction error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )

    finally:

        REQUEST_LATENCY.observe(
            time.perf_counter() - start_time
        )


@app.get("/metrics")
def metrics():

    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
