-- =============================================================================
-- Phase 1: Analytical SQL Queries Answering 5 Core Business Questions
-- Project: Bank Customer Churn & Retention Analytics
-- =============================================================================

-- =============================================================================
-- QUESTION 1: Geographic Distribution of Churn & Total Balance at Risk
-- Business Problem: Which markets have the highest churn rate and how much capital
-- is lost in customer balances across Germany, France, and Spain?
-- =============================================================================
SELECT
    geography,
    COUNT(customer_id) AS total_customers,
    SUM(churn) AS churned_customers,
    ROUND(AVG(churn) * 100.0, 2) AS churn_rate_pct,
    ROUND(SUM(balance), 2) AS total_deposit_base,
    ROUND(SUM(CASE WHEN churn = 1 THEN balance ELSE 0 END), 2) AS total_balance_lost,
    ROUND(
        SUM(CASE WHEN churn = 1 THEN balance ELSE 0 END) * 100.0 / NULLIF(SUM(balance), 0),
        2
    ) AS balance_loss_pct,
    ROUND(SUM(CASE WHEN churn = 1 THEN estimated_annual_revenue ELSE 0 END), 2) AS annual_revenue_at_risk
FROM analytics_customer_churn
GROUP BY geography
ORDER BY churn_rate_pct DESC;


-- =============================================================================
-- QUESTION 2: Age Demographics and Credit Tier Vulnerability Matrix
-- Business Problem: Which age cohorts and credit score tiers are most prone to churn?
-- Are high credit score customers staying loyal or churning at similar rates?
-- =============================================================================
SELECT
    age_group,
    credit_tier,
    COUNT(customer_id) AS customer_count,
    SUM(churn) AS churned_count,
    ROUND(AVG(churn) * 100.0, 2) AS churn_rate_pct,
    ROUND(AVG(balance), 2) AS avg_balance,
    RANK() OVER (ORDER BY AVG(churn) DESC) AS vulnerability_rank
FROM analytics_customer_churn
GROUP BY age_group, credit_tier
HAVING COUNT(customer_id) >= 50
ORDER BY churn_rate_pct DESC;


-- =============================================================================
-- QUESTION 3: Product Holding Depth (Product Bundling vs Attrition)
-- Business Problem: How does product holding (1, 2, 3, or 4 bank products)
-- influence churn? Is there an optimal cross-sell threshold?
-- =============================================================================
SELECT
    num_of_products,
    COUNT(customer_id) AS customer_count,
    ROUND(COUNT(customer_id) * 100.0 / SUM(COUNT(customer_id)) OVER (), 2) AS pct_of_customer_base,
    SUM(churn) AS churned_count,
    ROUND(AVG(churn) * 100.0, 2) AS churn_rate_pct,
    ROUND(AVG(balance), 2) AS avg_balance,
    ROUND(SUM(CASE WHEN churn = 1 THEN estimated_clv ELSE 0 END), 2) AS clv_lost_usd
FROM analytics_customer_churn
GROUP BY num_of_products
ORDER BY num_of_products ASC;


-- =============================================================================
-- QUESTION 4: The Inactivity Penalty & High-Balance Vulnerability
-- Business Problem: What is the churn rate among inactive members compared to active ones?
-- What happens when high-balance customers (> $100k) become inactive?
-- =============================================================================
SELECT
    CASE WHEN is_active_member = 1 THEN 'Active Member' ELSE 'Inactive Member' END AS member_status,
    balance_tier,
    COUNT(customer_id) AS total_customers,
    SUM(churn) AS churned_count,
    ROUND(AVG(churn) * 100.0, 2) AS churn_rate_pct,
    ROUND(SUM(CASE WHEN churn = 1 THEN balance ELSE 0 END), 2) AS balance_lost,
    ROUND(AVG(estimated_clv), 2) AS avg_clv
FROM analytics_customer_churn
GROUP BY is_active_member, balance_tier
ORDER BY member_status, churn_rate_pct DESC;


-- =============================================================================
-- QUESTION 5: High-Value Customer Defection & Cumulative CLV at Risk
-- Business Problem: Using Window Functions, identify the top decile of customers
-- by Estimated Lifetime Value (CLV) and quantify their cumulative churn exposure.
-- =============================================================================
WITH ranked_customers AS (
    SELECT
        customer_id,
        surname,
        geography,
        age_group,
        credit_tier,
        balance,
        num_of_products,
        is_active_member,
        estimated_clv,
        churn,
        NTILE(10) OVER (ORDER BY estimated_clv DESC) AS clv_decile
    FROM analytics_customer_churn
)
SELECT
    clv_decile,
    COUNT(customer_id) AS customers_in_decile,
    ROUND(MIN(estimated_clv), 2) AS min_clv_in_decile,
    ROUND(MAX(estimated_clv), 2) AS max_clv_in_decile,
    SUM(churn) AS churned_customers,
    ROUND(AVG(churn) * 100.0, 2) AS decile_churn_rate_pct,
    ROUND(SUM(CASE WHEN churn = 1 THEN balance ELSE 0 END), 2) AS total_balance_lost,
    ROUND(SUM(CASE WHEN churn = 1 THEN estimated_clv ELSE 0 END), 2) AS total_clv_lost,
    ROUND(
        SUM(SUM(CASE WHEN churn = 1 THEN estimated_clv ELSE 0 END)) OVER (ORDER BY clv_decile ASC),
        2
    ) AS running_cumulative_clv_lost
FROM ranked_customers
GROUP BY clv_decile
ORDER BY clv_decile ASC;
