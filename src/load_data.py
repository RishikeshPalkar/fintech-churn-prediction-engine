"""
Pipeline for Phase 1: Data Ingestion, Cleaning, and Analytical Feature Engineering
Loads raw data into SQL, computes Customer Lifetime Value (CLV), creates segmentation tiers,
and saves processed artifacts for Power BI and ML modeling.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import logging
from sqlalchemy import text
from src.database import get_engine

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "bank_customer_churn.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "bank_customer_churn_cleaned.csv"


def clean_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardizes schema and adds business-critical features:
    - Credit score tiers
    - Age demographic cohorts
    - Tenure bands
    - Balance tiers
    - Balance to salary ratio
    - Estimated Annual Revenue & Customer Lifetime Value (CLV)
    """
    df = df.copy()

    # Standardize column names to lower snake_case
    df.columns = [
        c.strip().lower().replace(" ", "_").replace("-", "_")
        for c in df.columns
    ]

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

    # Basic data hygiene
    df["customer_id"] = df["customer_id"].astype(np.int64)
    df["surname"] = df["surname"].astype(str).str.strip().str.title()
    df["geography"] = df["geography"].astype(str).str.strip()
    df["gender"] = df["gender"].astype(str).str.strip()
    df["balance"] = df["balance"].round(2)
    df["estimated_salary"] = df["estimated_salary"].round(2)

    # 1. Financial Ratio: Balance to Salary
    df["balance_to_salary_ratio"] = (df["balance"] / df["estimated_salary"].replace(0, np.nan)).round(4).fillna(0)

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
    df["credit_tier"] = np.select(conditions_credit, choices_credit, default="Unknown")

    # 3. Age Demographic Groups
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
    df["age_group"] = np.select(conditions_age, choices_age, default="Unknown")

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
    df["tenure_band"] = np.select(conditions_tenure, choices_tenure, default="Unknown")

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
    df["balance_tier"] = np.select(conditions_balance, choices_balance, default="Unknown")

    # 6. Customer Lifetime Value (CLV) & Revenue Modeling
    # Net Interest Margin (2.5%) + Product Fees ($120/ea) + Card Fees ($50) * Activity Multiplier
    activity_multiplier = np.where(df["is_active_member"] == 1, 1.0, 0.6)
    annual_revenue = (
        (df["balance"] * 0.025) +
        (df["num_of_products"] * 120.0) +
        (df["has_credit_card"] * 50.0)
    ) * activity_multiplier

    df["estimated_annual_revenue"] = annual_revenue.round(2)
    # CLV = Annual Revenue * Tenure (bounded minimum 1 year for new accounts)
    df["estimated_clv"] = (annual_revenue * df["tenure"].clip(lower=1)).round(2)

    return df


def load_pipeline():
    logger.info(f"Loading raw data from {RAW_DATA_PATH}...")
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw data file not found at {RAW_DATA_PATH}")

    df_raw = pd.read_csv(RAW_DATA_PATH)
    logger.info(f"Raw records loaded: {len(df_raw)} rows, {df_raw.shape[1]} columns.")

    df_clean = clean_and_engineer_features(df_raw)
    logger.info(f"Feature engineering complete. Processed shape: {df_clean.shape}")

    # Save to processed CSV
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(PROCESSED_DATA_PATH, index=False)
    logger.info(f"Processed dataset saved to {PROCESSED_DATA_PATH}")

    # Load into SQL database
    engine, dialect = get_engine(use_sqlite_fallback=True)
    logger.info(f"Syncing tables to {dialect} database...")

    with engine.begin() as conn:
        # Load raw table
        df_raw.to_sql("raw_bank_churn", conn, if_exists="replace", index=False, chunksize=2000)
        # Load analytics table
        df_clean.to_sql("analytics_customer_churn", conn, if_exists="replace", index=False, chunksize=2000)

    logger.info(f"Tables successfully created and populated in {dialect}!")
    return df_clean


def run_business_queries_summary():
    """
    Executes core SQL aggregations answering the 5 business questions
    and prints key insights for Phase 1 reporting.
    """
    engine, dialect = get_engine()
    print("\n" + "="*80)
    print("PHASE 1: 5 BUSINESS QUESTIONS - SQL INSIGHTS SUMMARY")
    print("="*80)

    queries = {
        "Q1: Geography Churn & Balance at Risk": """
            SELECT
                geography,
                COUNT(customer_id) AS total_customers,
                SUM(churn) AS churned_customers,
                ROUND(AVG(churn) * 100.0, 2) AS churn_rate_pct,
                ROUND(SUM(CASE WHEN churn = 1 THEN balance ELSE 0 END), 2) AS total_balance_lost,
                ROUND(SUM(CASE WHEN churn = 1 THEN estimated_annual_revenue ELSE 0 END), 2) AS annual_revenue_at_risk
            FROM analytics_customer_churn
            GROUP BY geography
            ORDER BY churn_rate_pct DESC;
        """,
        "Q2: Age Group Vulnerability": """
            SELECT
                age_group,
                COUNT(customer_id) AS customer_count,
                SUM(churn) AS churned_count,
                ROUND(AVG(churn) * 100.0, 2) AS churn_rate_pct,
                ROUND(AVG(balance), 2) AS avg_balance
            FROM analytics_customer_churn
            GROUP BY age_group
            ORDER BY churn_rate_pct DESC;
        """,
        "Q3: Product Bundling Depth vs Churn": """
            SELECT
                num_of_products,
                COUNT(customer_id) AS customer_count,
                ROUND(COUNT(customer_id) * 100.0 / (SELECT COUNT(*) FROM analytics_customer_churn), 2) AS pct_of_base,
                SUM(churn) AS churned_count,
                ROUND(AVG(churn) * 100.0, 2) AS churn_rate_pct
            FROM analytics_customer_churn
            GROUP BY num_of_products
            ORDER BY num_of_products ASC;
        """,
        "Q4: Inactivity & High Balance Risk": """
            SELECT
                CASE WHEN is_active_member = 1 THEN 'Active' ELSE 'Inactive' END AS member_status,
                balance_tier,
                COUNT(customer_id) AS total_customers,
                SUM(churn) AS churned_count,
                ROUND(AVG(churn) * 100.0, 2) AS churn_rate_pct,
                ROUND(SUM(CASE WHEN churn = 1 THEN balance ELSE 0 END), 2) AS balance_lost
            FROM analytics_customer_churn
            WHERE balance_tier IN ('High ($100k-$150k)', 'Ultra High (>$150k)')
            GROUP BY is_active_member, balance_tier
            ORDER BY member_status, churn_rate_pct DESC;
        """,
        "Q5: Top CLV Customers Lost (Decile 1)": """
            WITH ranked AS (
                SELECT
                    customer_id,
                    surname,
                    balance,
                    estimated_clv,
                    churn,
                    NTILE(10) OVER (ORDER BY estimated_clv DESC) AS clv_decile
                FROM analytics_customer_churn
            )
            SELECT
                clv_decile,
                COUNT(*) AS total_in_decile,
                SUM(churn) AS churned_count,
                ROUND(AVG(churn) * 100.0, 2) AS churn_rate_pct,
                ROUND(SUM(CASE WHEN churn = 1 THEN balance ELSE 0 END), 2) AS balance_lost,
                ROUND(SUM(CASE WHEN churn = 1 THEN estimated_clv ELSE 0 END), 2) AS clv_lost
            FROM ranked
            WHERE clv_decile IN (1, 2, 3)
            GROUP BY clv_decile
            ORDER BY clv_decile ASC;
        """
    }

    with engine.connect() as conn:
        for title, query in queries.items():
            print(f"\n--- {title} ---")
            df_res = pd.read_sql(text(query), conn)
            print(df_res.to_string(index=False))


if __name__ == "__main__":
    df = load_pipeline()
    run_business_queries_summary()

