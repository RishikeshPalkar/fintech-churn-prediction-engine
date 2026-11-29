"""
FastAPI Microservice for Bank Customer Churn Prediction & Risk Scoring
Serves real-time inference, batch scoring, model health, and explainability endpoints.
"""

from pathlib import Path
import logging
from typing import List
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    CustomerInput, CustomerBatchInput,
    PredictionOutput, BatchPredictionOutput,
    ModelMetadataOutput
)
from src.features import derive_features, ALL_MODEL_FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"

app = FastAPI(
    title="Fintech Bank Customer Churn Prediction Engine",
    description="Production-ready REST API for evaluating customer attrition probability, financial value at risk, and retention actions.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS for frontend / Streamlit integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model state
model_artifact = None


def get_model():
    global model_artifact
    if model_artifact is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Run 'python src/train.py' first.")
        logger.info(f"Loading champion model from {MODEL_PATH}...")
        model_artifact = joblib.load(MODEL_PATH)
        logger.info(f"Model '{model_artifact.get('model_name')}' loaded successfully.")
    return model_artifact


def score_dataframe(df_raw: pd.DataFrame) -> List[dict]:
    artifact = get_model()
    pipeline = artifact["pipeline"]
    opt_threshold = artifact.get("optimal_threshold", 0.40)

    # Automatically derive financial & demographic features
    df_enriched = derive_features(df_raw)
    df_features = df_enriched[ALL_MODEL_FEATURES]

    # Model inference
    probabilities = pipeline.predict_proba(df_features)[:, 1]

    results = []
    for i, prob in enumerate(probabilities):
        clv = float(df_enriched.iloc[i]["estimated_clv"])
        prob_val = round(float(prob), 4)
        pred = 1 if prob_val >= opt_threshold else 0

        if prob_val >= 0.60:
            risk_level = "High Risk"
            action = "Urgent: Assign Relationship Manager, schedule direct call & offer deposit fee rebate."
        elif prob_val >= 0.35:
            risk_level = "Medium Risk"
            action = "Moderate: Enroll in automated customer satisfaction sequence & app engagement campaign."
        else:
            risk_level = "Low Risk"
            action = "Stable: Eligible for standard cross-sell and premium card upgrade offers."

        results.append({
            "churn_prediction": pred,
            "churn_probability": prob_val,
            "risk_level": risk_level,
            "recommended_action": action,
            "clv_estimate": clv
        })

    return results


@app.get("/", tags=["Health"])
def root():
    return {
        "service": "Fintech Bank Customer Churn Prediction Engine",
        "status": "online",
        "docs_url": "/docs",
        "health_check": "/health"
    }


@app.get("/health", tags=["Health"])
def health_check():
    try:
        artifact = get_model()
        return {
            "status": "healthy",
            "model_loaded": True,
            "model_name": artifact.get("model_name"),
            "optimal_threshold": artifact.get("optimal_threshold")
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model unavailable: {str(e)}"
        )


@app.get("/model/info", response_model=ModelMetadataOutput, tags=["Model"])
def get_model_info():
    artifact = get_model()
    metrics_list = artifact.get("metrics", [])
    champ_metric = metrics_list[0] if metrics_list else {}

    return {
        "model_name": artifact.get("model_name", "Unknown"),
        "optimal_threshold": artifact.get("optimal_threshold", 0.40),
        "roc_auc": champ_metric.get("ROC_AUC", 0.0),
        "pr_auc": champ_metric.get("PR_AUC", 0.0),
        "f1_score": champ_metric.get("F1_Default", 0.0),
        "feature_count": len(artifact.get("feature_names", []))
    }


@app.post("/predict", response_model=PredictionOutput, tags=["Inference"])
def predict_single_customer(customer: CustomerInput):
    try:
        df_single = pd.DataFrame([customer.model_dump()])
        scored = score_dataframe(df_single)
        return scored[0]
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionOutput, tags=["Inference"])
def predict_batch_customers(batch: CustomerBatchInput):
    try:
        data_records = [c.model_dump() for c in batch.customers]
        df_batch = pd.DataFrame(data_records)
        scored = score_dataframe(df_batch)

        high_c = sum(1 for s in scored if s["risk_level"] == "High Risk")
        med_c = sum(1 for s in scored if s["risk_level"] == "Medium Risk")
        low_c = sum(1 for s in scored if s["risk_level"] == "Low Risk")

        return {
            "total_customers_scored": len(scored),
            "high_risk_count": high_c,
            "medium_risk_count": med_c,
            "low_risk_count": low_c,
            "predictions": scored
        }
    except Exception as e:
        logger.error(f"Batch inference error: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))
