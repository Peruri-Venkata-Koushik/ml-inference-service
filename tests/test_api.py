import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_predict_setosa():
    """Setosa has very small petals — classic example."""
    response = client.post("/predict", json={
        "sepal_length": 5.1, "sepal_width": 3.5,
        "petal_length": 1.4, "petal_width": 0.2
    })
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_class"] == "setosa"
    assert 0 <= data["confidence"] <= 1


def test_predict_versicolor():
    response = client.post("/predict", json={
        "sepal_length": 7.0, "sepal_width": 3.2,
        "petal_length": 4.7, "petal_width": 1.4
    })
    assert response.status_code == 200
    assert response.json()["predicted_class"] == "versicolor"


def test_predict_virginica():
    response = client.post("/predict", json={
        "sepal_length": 6.3, "sepal_width": 3.3,
        "petal_length": 6.0, "petal_width": 2.5
    })
    assert response.status_code == 200
    assert response.json()["predicted_class"] == "virginica"


def test_invalid_input_returns_422():
    """Missing required fields should return validation error."""
    response = client.post("/predict", json={"sepal_length": "not_a_number"})
    assert response.status_code == 422


def test_probabilities_sum_to_one():
    response = client.post("/predict", json={
        "sepal_length": 5.1, "sepal_width": 3.5,
        "petal_length": 1.4, "petal_width": 0.2
    })
    probs = response.json()["all_probabilities"]
    total = sum(probs.values())
    assert abs(total - 1.0) < 0.01