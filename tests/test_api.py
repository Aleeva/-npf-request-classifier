
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


@pytest.mark.parametrize(
    "text, expected_label",
    [
        (
            "Как перевести пенсионные накопления в другой НПФ?",
            "ops"
        ),
        (
            "Как получить государственное софинансирование по ПДС?",
            "pds"
        ),
        (
            "Когда мне перечислят пенсионную выплату?",
            "payments"
        ),
        (
            "Хочу досрочно расторгнуть договор",
            "termination"
        ),
        (
            "Хочу изменить паспортные данные",
            "personal_data"
        ),
    ]
)
def test_prediction(client, text, expected_label):
    response = client.post(
        "/predict",
        json={"text": text}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["label"] == expected_label
    assert result["model_version"]
    assert result["latency_ms"] >= 0


@pytest.mark.parametrize(
    "text",
    [
        "",
        "123456789",
        "!!!???",
        " ",
        "а",
        "а" * 2001,
    ]
)
def test_invalid_input(client, text):
    response = client.post(
        "/predict",
        json={"text": text}
    )

    assert response.status_code == 422


def test_missing_text(client):
    response = client.post(
        "/predict",
        json={}
    )

    assert response.status_code == 422


def test_metrics(client):
    client.post(
        "/predict",
        json={"text": "Хочу изменить паспортные данные"}
    )

    response = client.get("/metrics")

    assert response.status_code == 200
    assert "npf_requests_total" in response.text
    assert "npf_predictions_total" in response.text
    assert "npf_request_duration_seconds" in response.text
