-- =============================================================================
-- Phase 1: Database Setup and Raw Ingestion Schema
-- Project: Bank Customer Churn & Retention Analytics
-- =============================================================================

-- Drop tables if re-running
DROP TABLE IF EXISTS raw_bank_churn CASCADE;

-- Raw Data Table definition reflecting the 10,000 raw customer records
CREATE TABLE raw_bank_churn (
    customer_id         BIGINT PRIMARY KEY,
    surname             VARCHAR(100),
    credit_score        INT NOT NULL,
    geography           VARCHAR(50) NOT NULL,
    gender              VARCHAR(20) NOT NULL,
    age                 INT NOT NULL,
    tenure              INT NOT NULL,
    balance             NUMERIC(15, 2) NOT NULL,
    num_of_products     INT NOT NULL,
    has_credit_card     SMALLINT NOT NULL,
    is_active_member    SMALLINT NOT NULL,
    estimated_salary    NUMERIC(15, 2) NOT NULL,
    churn               SMALLINT NOT NULL
);

-- Indexes for performance
CREATE INDEX idx_raw_churn_geography ON raw_bank_churn(geography);
CREATE INDEX idx_raw_churn_churn ON raw_bank_churn(churn);
CREATE INDEX idx_raw_churn_tenure ON raw_bank_churn(tenure);
