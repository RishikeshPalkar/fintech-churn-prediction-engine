"""
Pydantic Validation Schemas for FastAPI Churn Prediction Service
Provides robust type validation, ranges, and rich Swagger API documentation examples.
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class CustomerInput(BaseModel):
    credit_score: int = Field(..., ge=300, le=850, description="Credit score between 300 and 850")
    geography: Literal["France", "Germany", "Spain"] = Field(..., description="Country of residence")
    gender: Literal["Male", "Female"] = Field(..., description="Customer gender")
    age: int = Field(..., ge=18, le=100, description="Customer age in years")
    tenure: int = Field(..., ge=0, le=10, description="Years with bank")
    balance: float = Field(..., ge=0.0, description="Current account balance ($)")
    num_of_products: int = Field(..., ge=1, le=4, description="Number of bank products held")
    has_credit_card: int = Field(..., ge=0, le=1, description="1 if customer holds credit card, else 0")
    is_active_member: int = Field(..., ge=0, le=1, description="1 if customer is active bank member, else 0")
    estimated_salary: float = Field(..., ge=0.0, description="Estimated annual income ($)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "credit_score": 640,
                "geography": "Germany",
                "gender": "Female",
                "age": 49,
                "tenure": 4,
                "balance": 115000.00,
                "num_of_products": 3,
                "has_credit_card": 1,
                "is_active_member": 0,
                "estimated_salary": 92000.00
            }
        }
    }


class CustomerBatchInput(BaseModel):
    customers: List[CustomerInput] = Field(..., min_length=1, description="List of customer records to score")


class PredictionOutput(BaseModel):
    churn_prediction: int = Field(..., description="0 for Retained, 1 for Churn")
    churn_probability: float = Field(..., description="Estimated churn risk probability (0.0 to 1.0)")
    risk_level: Literal["Low Risk", "Medium Risk", "High Risk"] = Field(..., description="Categorical risk tier")
    recommended_action: str = Field(..., description="Data-driven proactive retention recommendation")
    clv_estimate: float = Field(..., description="Estimated Lifetime Value of customer ($)")


class BatchPredictionOutput(BaseModel):
    total_customers_scored: int
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int
    predictions: List[PredictionOutput]


class ModelMetadataOutput(BaseModel):
    model_name: str
    optimal_threshold: float
    roc_auc: float
    pr_auc: float
    f1_score: float
    feature_count: int
