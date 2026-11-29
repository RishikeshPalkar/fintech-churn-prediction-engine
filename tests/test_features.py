import pandas as pd
import numpy as np
from src.features import derive_features, build_preprocessor, ALL_MODEL_FEATURES

def test_derive_features():
    df_raw = pd.DataFrame([{
        "customerid": 15634602,
        "surname": "Hargrave",
        "creditscore": 619,
        "geography": "France",
        "gender": "Female",
        "age": 42,
        "tenure": 2,
        "balance": 50000.0,
        "numofproducts": 1,
        "hascrcard": 1,
        "isactivemember": 1,
        "estimatedsalary": 100000.0,
        "exited": 1
    }])
    df_derived = derive_features(df_raw)

    assert "credit_tier" in df_derived.columns
    assert "age_group" in df_derived.columns
    assert "balance_tier" in df_derived.columns
    assert "estimated_clv" in df_derived.columns
    assert "balance_to_salary_ratio" in df_derived.columns

    assert df_derived["credit_tier"].iloc[0] == "Fair (580-669)"
    assert df_derived["age_group"].iloc[0] == "30-44 (Prime Adult)"
    assert df_derived["balance_tier"].iloc[0] == "Low (<$50k)"
    assert df_derived["balance_to_salary_ratio"].iloc[0] == 0.5
    assert df_derived["estimated_clv"].iloc[0] > 0

def test_preprocessor_transformation():
    preprocessor = build_preprocessor()
    df_raw = pd.DataFrame([{
        "customer_id": 1,
        "credit_score": 700,
        "geography": "Germany",
        "gender": "Male",
        "age": 35,
        "tenure": 5,
        "balance": 80000.0,
        "num_of_products": 2,
        "has_credit_card": 1,
        "is_active_member": 1,
        "estimated_salary": 90000.0
    }])
    df_feat = derive_features(df_raw)[ALL_MODEL_FEATURES]
    X_trans = preprocessor.fit_transform(df_feat)

    assert X_trans.shape[0] == 1
    assert not np.isnan(X_trans).any()
