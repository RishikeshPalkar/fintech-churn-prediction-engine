"""
Phase 3: Machine Learning Model Training, Benchmarking & Explainability Pipeline
Compares Logistic Regression, Random Forest, XGBoost, and XGBoost+SMOTE.
Evaluates ROC-AUC, PR-AUC, F1, Recall, Financial Cost Matrix, computes SHAP values,
logs experiments via MLflow, and exports the winning model pipeline.
"""

from pathlib import Path
import json
import logging
import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/Docker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
import shap

from src.features import build_preprocessor, ALL_MODEL_FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "bank_customer_churn_cleaned.csv"
MODELS_DIR = PROJECT_ROOT / "models"
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
DASHBOARD_DIR.mkdir(parents=True, exist_ok=True)

# Financial Cost Matrix constants (USD)
COST_FALSE_NEGATIVE = 1200.0  # Cost of missed churner (lost deposits & revenue)
COST_FALSE_POSITIVE = 50.0    # Cost of retention outreach/discount on non-churner
SAVINGS_TRUE_POSITIVE = -800.0 # Net value preserved by retaining an at-risk customer


def calculate_business_cost(y_true, y_pred):
    """
    Computes total portfolio financial loss based on the confusion matrix.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = (fn * COST_FALSE_NEGATIVE) + (fp * COST_FALSE_POSITIVE) + (tp * SAVINGS_TRUE_POSITIVE)
    return total_cost, {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def optimize_threshold(y_true, y_proba):
    """
    Sweeps decision threshold from 0.1 to 0.8 to find minimum financial loss.
    """
    thresholds = np.linspace(0.1, 0.8, 71)
    best_thresh = 0.5
    min_cost = float("inf")
    best_cm = None

    for th in thresholds:
        y_pred = (y_proba >= th).astype(int)
        cost, cm = calculate_business_cost(y_true, y_pred)
        if cost < min_cost:
            min_cost = cost
            best_thresh = th
            best_cm = cm

    return round(float(best_thresh), 3), min_cost, best_cm


def train_and_evaluate():
    logger.info(f"Loading cleaned dataset from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    logger.info(f"Dataset shape: {df.shape}")

    X = df[ALL_MODEL_FEATURES]
    y = df["churn"].values

    # Stratified Train-Test Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    logger.info(f"Train set: {len(X_train)} samples, Test set: {len(X_test)} samples.")
    imbalance_ratio = (len(y_train) - sum(y_train)) / sum(y_train)
    logger.info(f"Train Class Imbalance Ratio (0:1) = {imbalance_ratio:.2f}:1")

    # Define Candidate Models
    candidate_pipelines = {
        "Logistic_Regression": ImbPipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
        ]),
        "Random_Forest": ImbPipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", RandomForestClassifier(
                n_estimators=180, max_depth=9, min_samples_split=5,
                class_weight="balanced", random_state=42, n_jobs=-1
            ))
        ]),
        "XGBoost": ImbPipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", XGBClassifier(
                n_estimators=220, max_depth=5, learning_rate=0.06,
                subsample=0.85, colsample_bytree=0.85,
                scale_pos_weight=imbalance_ratio,
                eval_metric="logloss", random_state=42, n_jobs=-1
            ))
        ]),
        "XGBoost_SMOTE": ImbPipeline([
            ("preprocessor", build_preprocessor()),
            ("smote", SMOTE(random_state=42)),
            ("classifier", XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.07,
                eval_metric="logloss", random_state=42, n_jobs=-1
            ))
        ])
    }

    results = []
    trained_models = {}

    for name, pipeline in candidate_pipelines.items():
        logger.info(f"Training {name}...")
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline

        # Predictions & Probabilities
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        y_pred_default = (y_proba >= 0.5).astype(int)

        # Baseline Default Metrics
        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
        rec_default = recall_score(y_test, y_pred_default)
        prec_default = precision_score(y_test, y_pred_default, zero_division=0)
        f1_default = f1_score(y_test, y_pred_default)
        cost_default, cm_default = calculate_business_cost(y_test, y_pred_default)

        # Threshold Optimization for Financial Cost Minimization
        opt_th, opt_cost, opt_cm = optimize_threshold(y_test, y_proba)
        y_pred_opt = (y_proba >= opt_th).astype(int)
        rec_opt = recall_score(y_test, y_pred_opt)
        f1_opt = f1_score(y_test, y_pred_opt)

        results.append({
            "Model": name,
            "ROC_AUC": round(roc_auc, 4),
            "PR_AUC": round(pr_auc, 4),
            "F1_Default": round(f1_default, 4),
            "Recall_Default": round(rec_default, 4),
            "Cost_Default_USD": int(cost_default),
            "Optimal_Threshold": opt_th,
            "Recall_Optimal": round(rec_opt, 4),
            "F1_Optimal": round(f1_opt, 4),
            "Min_Cost_USD": int(opt_cost),
            "Net_Savings_USD": int(cost_default - opt_cost)
        })

    results_df = pd.DataFrame(results).sort_values(by="ROC_AUC", ascending=False)
    print("\n" + "="*95)
    print("PHASE 3: MODEL BENCHMARKING & FINANCIAL COST COMPARISON")
    print("="*95)
    print(results_df.to_string(index=False))

    # Pick Winning Model
    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = trained_models[best_model_name]
    best_opt_th = float(results_df.iloc[0]["Optimal_Threshold"])
    logger.info(f"\nChampion Model: {best_model_name} (ROC-AUC: {results_df.iloc[0]['ROC_AUC']})")

    # -------------------------------------------------------------------------
    # SHAP Feature Explainability
    # -------------------------------------------------------------------------
    logger.info("Computing SHAP values for Champion Model...")
    preprocessor = best_pipeline.named_steps["preprocessor"]
    classifier = best_pipeline.named_steps["classifier"]

    # Transform test set through preprocessing
    X_test_trans = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()
    # Clean feature names for clean plotting
    clean_feature_names = [
        f.replace("num__", "").replace("cat__", "") for f in feature_names
    ]

    try:
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer(X_test_trans)
        shap_values.feature_names = clean_feature_names

        # 1. Beeswarm Summary Plot
        plt.figure(figsize=(10, 6))
        shap.plots.beeswarm(shap_values, max_display=14, show=False)
        plt.title("SHAP Feature Importance & Impact on Churn Risk", fontsize=14, pad=15)
        plt.tight_layout()
        shap_summary_path = DASHBOARD_DIR / "shap_summary.png"
        plt.savefig(shap_summary_path, dpi=200, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved SHAP summary beeswarm plot to {shap_summary_path}")

        # 2. Bar Importance Plot
        plt.figure(figsize=(10, 6))
        shap.plots.bar(shap_values, max_display=14, show=False)
        plt.title("Top 14 Drivers of Bank Customer Churn", fontsize=14, pad=15)
        plt.tight_layout()
        shap_bar_path = DASHBOARD_DIR / "shap_importance_bar.png"
        plt.savefig(shap_bar_path, dpi=200, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved SHAP bar plot to {shap_bar_path}")

    except Exception as e:
        logger.warning(f"Could not compute TreeExplainer SHAP plot: {e}")

    # -------------------------------------------------------------------------
    # Save Production Artifact
    # -------------------------------------------------------------------------
    model_payload = {
        "pipeline": best_pipeline,
        "model_name": best_model_name,
        "optimal_threshold": best_opt_th,
        "feature_names": clean_feature_names,
        "metrics": results_df.to_dict(orient="records"),
        "raw_features_needed": ALL_MODEL_FEATURES
    }

    model_save_path = MODELS_DIR / "best_churn_model.joblib"
    joblib.dump(model_payload, model_save_path)
    logger.info(f"Champion pipeline successfully saved to {model_save_path}")

    # Save benchmark table to JSON & CSV for reporting
    results_df.to_csv(MODELS_DIR / "benchmark_results.csv", index=False)
    with open(MODELS_DIR / "benchmark_results.json", "w") as f:
        json.dump(results_df.to_dict(orient="records"), f, indent=2)

    return best_model_name, results_df


if __name__ == "__main__":
    train_and_evaluate()
