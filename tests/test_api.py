from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_api_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert "model_name" in data

def test_api_model_info():
    response = client.get("/model/info")
    assert response.status_code == 200
    data = response.json()
    assert "model_name" in data
    assert data["roc_auc"] > 0.70
    assert data["feature_count"] > 0

def test_single_prediction_valid():
    payload = {
        "credit_score": 650,
        "geography": "Germany",
        "gender": "Female",
        "age": 48,
        "tenure": 4,
        "balance": 115000.0,
        "num_of_products": 3,
        "has_credit_card": 1,
        "is_active_member": 0,
        "estimated_salary": 92000.0
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "churn_prediction" in data
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert data["risk_level"] in ["Low Risk", "Medium Risk", "High Risk"]
    assert len(data["recommended_action"]) > 5
    assert data["clv_estimate"] > 0

def test_single_prediction_invalid():
    # Credit score > 850 should trigger 422 Unprocessable Entity
    invalid_payload = {
        "credit_score": 9999,
        "geography": "France",
        "gender": "Female",
        "age": 25,
        "tenure": 2,
        "balance": 1000.0,
        "num_of_products": 1,
        "has_credit_card": 1,
        "is_active_member": 1,
        "estimated_salary": 50000.0
    }
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422

def test_batch_prediction():
    payload = {
        "customers": [
            {
                "credit_score": 600,
                "geography": "France",
                "gender": "Male",
                "age": 30,
                "tenure": 2,
                "balance": 0.0,
                "num_of_products": 1,
                "has_credit_card": 1,
                "is_active_member": 1,
                "estimated_salary": 60000.0
            },
            {
                "credit_score": 720,
                "geography": "Germany",
                "gender": "Female",
                "age": 52,
                "tenure": 5,
                "balance": 130000.0,
                "num_of_products": 3,
                "has_credit_card": 0,
                "is_active_member": 0,
                "estimated_salary": 85000.0
            }
        ]
    }
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_customers_scored"] == 2
    assert len(data["predictions"]) == 2
    assert "high_risk_count" in data
