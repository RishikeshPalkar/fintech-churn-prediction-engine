-- =============================================================================
-- Phase 1: Data Cleaning, Enrichment, and Feature Engineering in SQL
-- Project: Bank Customer Churn & Retention Analytics
-- =============================================================================

DROP TABLE IF EXISTS analytics_customer_churn CASCADE;

CREATE TABLE analytics_customer_churn AS
WITH base_cleaned AS (
    SELECT
        customer_id,
        INITCAP(TRIM(surname)) AS surname,
        credit_score,
        TRIM(geography) AS geography,
        TRIM(gender) AS gender,
        age,
        tenure,
        ROUND(balance, 2) AS balance,
        num_of_products,
        has_credit_card,
        is_active_member,
        ROUND(estimated_salary, 2) AS estimated_salary,
        churn,
        
        -- Ratio of balance to estimated salary (shows deposit commitment)
        ROUND(balance / NULLIF(estimated_salary, 0), 4) AS balance_to_salary_ratio
    FROM raw_bank_churn
    WHERE customer_id IS NOT NULL
      AND age >= 18
      AND credit_score >= 300
)
SELECT
    *,
    -- 1. Credit Score Tiers (FICO Standard)
    CASE
        WHEN credit_score < 580 THEN 'Poor (<580)'
        WHEN credit_score BETWEEN 580 AND 669 THEN 'Fair (580-669)'
        WHEN credit_score BETWEEN 670 AND 739 THEN 'Good (670-739)'
        WHEN credit_score BETWEEN 740 AND 799 THEN 'Very Good (740-799)'
        ELSE 'Exceptional (800+)'
    END AS credit_tier,

    -- 2. Age Demographic Cohorts
    CASE
        WHEN age < 30 THEN '18-29 (Young Adult)'
        WHEN age BETWEEN 30 AND 44 THEN '30-44 (Prime Adult)'
        WHEN age BETWEEN 45 AND 59 THEN '45-59 (Middle Age)'
        ELSE '60+ (Senior)'
    END AS age_group,

    -- 3. Tenure Cohorts
    CASE
        WHEN tenure <= 2 THEN '0-2 Yrs (New)'
        WHEN tenure BETWEEN 3 AND 6 THEN '3-6 Yrs (Established)'
        ELSE '7-10 Yrs (Loyal)'
    END AS tenure_band,

    -- 4. Balance Segment
    CASE
        WHEN balance = 0 THEN 'Zero Balance'
        WHEN balance <= 50000 THEN 'Low (<$50k)'
        WHEN balance <= 100000 THEN 'Mid ($50k-$100k)'
        WHEN balance <= 150000 THEN 'High ($100k-$150k)'
        ELSE 'Ultra High (>$150k)'
    END AS balance_tier,

    -- 5. Estimated Annual Revenue Generated per Customer ($)
    -- Assumes 2.5% Net Interest Margin (NIM) on deposits, $120 annual fee per product, $50 card fee, scaled by activity
    ROUND(
        ((balance * 0.025) + (num_of_products * 120.0) + (has_credit_card * 50.0)) *
        (CASE WHEN is_active_member = 1 THEN 1.0 ELSE 0.6 END),
        2
    ) AS estimated_annual_revenue,

    -- 6. Estimated Customer Lifetime Value (CLV in $)
    -- Product of estimated annual value and tenure-adjusted retention horizon
    ROUND(
        (((balance * 0.025) + (num_of_products * 120.0) + (has_credit_card * 50.0)) *
        (CASE WHEN is_active_member = 1 THEN 1.0 ELSE 0.6 END)) *
        (GREATEST(tenure, 1)),
        2
    ) AS estimated_clv

FROM base_cleaned;

-- Create primary key and analytical indexes
ALTER TABLE analytics_customer_churn ADD PRIMARY KEY (customer_id);
CREATE INDEX idx_analytics_geography ON analytics_customer_churn(geography);
CREATE INDEX idx_analytics_churn ON analytics_customer_churn(churn);
CREATE INDEX idx_analytics_credit_tier ON analytics_customer_churn(credit_tier);
CREATE INDEX idx_analytics_age_group ON analytics_customer_churn(age_group);
CREATE INDEX idx_analytics_clv ON analytics_customer_churn(estimated_clv DESC);
