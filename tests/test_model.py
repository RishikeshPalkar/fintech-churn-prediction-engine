from pathlib import Path
import joblib
import pandas as pd
from src.features import derive_features, ALL_MODEL_FEATURES

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_churn_model.joblib"

def test_model_artifact_exists_and_loads():
    assert MODEL_PATH.exists(), f"Model file missing at {MODEL_PATH}"
    artifact = joblib.load(MODEL_PATH)

    assert "pipeline" in artifact
    assert "model_name" in artifact
    assert "optimal_threshold" in artifact
    assert artifact["optimal_threshold"] > 0.0

def test_model_prediction_range():
    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"]

    test_input = pd.DataFrame([{
        "customer_id": 99999,
        "credit_score": 600,
        "geography": "Spain",
        "gender": "Female",
        "age": 40,
        "tenure": 3,
        "balance": 60000.0,
        "num_of_products": 2,
        "has_credit_card": 1,
        "is_active_member": 0,
        "estimated_salary": 75000.0
    }])
    df_feat = derive_features(test_input)[ALL_MODEL_FEATURES]
    probs = pipeline.predict_proba(df_feat)[:, 1]

    assert len(probs) == 1
    assert 0.0 <= probs[0] <= 1.0
