"""
Feature Engineering & Transformation Pipeline
Standardizes raw customer inputs, computes financial/demographic tiers,
and provides a Scikit-Learn ColumnTransformer for model training and inference.
"""

from typing import List, Tuple
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_FEATURES = [
    "geography",
    "gender",
    "credit_tier",
    "age_group",
    "tenure_band",
    "balance_tier"
]

NUMERICAL_FEATURES = [
    "credit_score",
    "age",
    "tenure",
    "balance",
    "num_of_products",
    "has_credit_card",
    "is_active_member",
    "estimated_salary",
    "balance_to_salary_ratio",
    "estimated_annual_revenue",
    "estimated_clv"
]

ALL_MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes business-critical financial ratios and demographic tiers
    from raw customer attributes to mirror the SQL analytics layer.
    """
    df = df.copy()

    # Standardize column names
    df.columns = [c.strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]

    # Map column names if needed
    col_mapping = {
        "customerid": "customer_id",
        "creditscore": "credit_score",
        "numofproducts": "num_of_products",
        "hascrcard": "has_credit_card",
        "isactivemember": "is_active_member",
        "estimatedsalary": "estimated_salary",
        "exited": "churn"
    }
    df = df.rename(columns=lambda c: col_mapping.get(c, c))

    # Basic type casting
    df["credit_score"] = df["credit_score"].astype(float)
    df["age"] = df["age"].astype(float)
    df["tenure"] = df["tenure"].astype(float)
    df["balance"] = df["balance"].astype(float)
    df["num_of_products"] = df["num_of_products"].astype(int)
    df["has_credit_card"] = df["has_credit_card"].astype(int)
    df["is_active_member"] = df["is_active_member"].astype(int)
    df["estimated_salary"] = df["estimated_salary"].astype(float)
    df["geography"] = df["geography"].astype(str).str.strip()
    df["gender"] = df["gender"].astype(str).str.strip()

    # 1. Financial Ratio: Balance to Salary
    df["balance_to_salary_ratio"] = (
        df["balance"] / df["estimated_salary"].replace(0, np.nan)
    ).fillna(0.0).round(4)

    # 2. Credit Score Tiering (FICO Standard)
    conditions_credit = [
        df["credit_score"] < 580,
        (df["credit_score"] >= 580) & (df["credit_score"] < 670),
        (df["credit_score"] >= 670) & (df["credit_score"] < 740),
        (df["credit_score"] >= 740) & (df["credit_score"] < 800),
        df["credit_score"] >= 800
    ]
    choices_credit = [
        "Poor (<580)",
        "Fair (580-669)",
        "Good (670-739)",
        "Very Good (740-799)",
        "Exceptional (800+)"
    ]
    df["credit_tier"] = np.select(conditions_credit, choices_credit, default="Fair (580-669)")

    # 3. Age Demographic Cohorts
    conditions_age = [
        df["age"] < 30,
        (df["age"] >= 30) & (df["age"] < 45),
        (df["age"] >= 45) & (df["age"] < 60),
        df["age"] >= 60
    ]
    choices_age = [
        "18-29 (Young Adult)",
        "30-44 (Prime Adult)",
        "45-59 (Middle Age)",
        "60+ (Senior)"
    ]
    df["age_group"] = np.select(conditions_age, choices_age, default="30-44 (Prime Adult)")

    # 4. Tenure Cohorts
    conditions_tenure = [
        df["tenure"] <= 2,
        (df["tenure"] >= 3) & (df["tenure"] <= 6),
        df["tenure"] > 6
    ]
    choices_tenure = [
        "0-2 Yrs (New)",
        "3-6 Yrs (Established)",
        "7-10 Yrs (Loyal)"
    ]
    df["tenure_band"] = np.select(conditions_tenure, choices_tenure, default="3-6 Yrs (Established)")

    # 5. Balance Tiering
    conditions_balance = [
        df["balance"] == 0,
        (df["balance"] > 0) & (df["balance"] <= 50000),
        (df["balance"] > 50000) & (df["balance"] <= 100000),
        (df["balance"] > 100000) & (df["balance"] <= 150000),
        df["balance"] > 150000
    ]
    choices_balance = [
        "Zero Balance",
        "Low (<$50k)",
        "Mid ($50k-$100k)",
        "High ($100k-$150k)",
        "Ultra High (>$150k)"
    ]
    df["balance_tier"] = np.select(conditions_balance, choices_balance, default="Low (<$50k)")

    # 6. Revenue & CLV Estimates
    activity_multiplier = np.where(df["is_active_member"] == 1, 1.0, 0.6)
    annual_revenue = (
        (df["balance"] * 0.025) +
        (df["num_of_products"] * 120.0) +
        (df["has_credit_card"] * 50.0)
    ) * activity_multiplier

    df["estimated_annual_revenue"] = annual_revenue.round(2)
    df["estimated_clv"] = (annual_revenue * df["tenure"].clip(lower=1)).round(2)

    return df


def build_preprocessor() -> ColumnTransformer:
    """
    Creates an industrial-grade ColumnTransformer for scaling and encoding.
    Ensures zero data leakage during cross-validation.
    """
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(
        drop="first",
        handle_unknown="ignore",
        sparse_output=False
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERICAL_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop"
    )
    return preprocessor
