"""API tests for the W12D1 ML service."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["model"] == "Random Forest"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["training_samples"] == 150
    assert len(response.json()["classes"]) == 3


def test_prediction_endpoint():
    response = client.post(
        "/predict",
        json={"features": [5.1, 3.5, 1.4, 0.2]},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["prediction"] == "setosa"
    assert result["class_index"] == 0
    assert len(result["probabilities"]) == 3


def test_prediction_rejects_wrong_feature_count():
    response = client.post(
        "/predict",
        json={"features": [5.1, 3.5]},
    )
    assert response.status_code == 422


def test_prediction_rejects_missing_features():
    response = client.post("/predict", json={})
    assert response.status_code == 422
