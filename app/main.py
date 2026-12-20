
import os
import time
import json
import logging
import uuid

from contextlib import asynccontextmanager

import mlflow
import pandas as pd

from fastapi import FastAPI, HTTPException, Response, Request
from pydantic import BaseModel

from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

from app.input_validation import validate_input


# Настройки сервиса

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MODEL_NAME = "npf-request-classifier"
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "champion")
SERVICE_VERSION = "1.0.0"

MODEL_URI = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"


LABEL_NAMES = {
    "ops": "Обязательное пенсионное страхование",
    "pds": "Программа долгосрочных сбережений",
    "payments": "Пенсионные выплаты",
    "termination": "Расторжение договора",
    "personal_data": "Изменение персональных данных",
}


# Настройка логирования

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s"
)

logger = logging.getLogger("npf-api")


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
    request_id: str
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
        MODEL_ALIAS
    )

    app.state.model_version = str(version.version)
    app.state.model_run_id = version.run_id

    app.state.model = mlflow.pyfunc.load_model(
        f"models:/{MODEL_NAME}/{version.version}"
    )

    logger.info(json.dumps({
        "event": "model_loaded",
        "model_name": MODEL_NAME,
        "model_version": app.state.model_version,
        "model_alias": MODEL_ALIAS,
        "run_id": app.state.model_run_id
    }, ensure_ascii=False))

    yield

    app.state.model = None


app = FastAPI(
    title="NPF Request Classifier",
    description=(
        "Сервис автоматической классификации "
        "обращений клиентов НПФ"
    ),
    version=SERVICE_VERSION,
    lifespan=lifespan
)


# Идентификация запросов и структурированные логи

@app.middleware("http")
async def request_logging(request: Request, call_next):

    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    start_time = time.perf_counter()
    status_code = 500

    try:

        response = await call_next(request)

        status_code = response.status_code

        response.headers["X-Request-ID"] = request_id

        return response

    finally:

        latency = (
            time.perf_counter() - start_time
        ) * 1000

        logger.info(json.dumps({
            "event": "http_request",
            "request_id": request_id,
            "method": request.method,
            "endpoint": request.url.path,
            "status_code": status_code,
            "model_version": getattr(
                app.state,
                "model_version",
                None
            ),
            "latency_ms": round(latency, 3)
        }, ensure_ascii=False))


# Основные endpoints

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


@app.get("/version")
def version():

    return {
        "service_version": SERVICE_VERSION,
        "model_name": MODEL_NAME,
        "model_version": app.state.model_version,
        "model_alias": MODEL_ALIAS,
        "run_id": app.state.model_run_id
    }


# Классификация обращений

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(
    request: PredictionRequest,
    http_request: Request
):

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
            request_id=http_request.state.request_id,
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

        logger.error(json.dumps({
            "event": "prediction_error",
            "request_id": http_request.state.request_id,
            "model_version": app.state.model_version,
            "error_type": type(error).__name__
        }, ensure_ascii=False))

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

