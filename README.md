# 🏦 Bank Customer Churn & Retention Analytics Platform

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.56-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-14%2B-336791.svg?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An enterprise-grade, end-to-end Machine Learning and Business Intelligence platform built to quantify financial capital at risk, uncover churn behavioral drivers, and equip banking executives and relationship managers with proactive retention strategies.

---

## 📌 Project Milestones & Roadmap

| Phase | Milestone | Core Tech Stack | Status |
|---|---|---|---|
| **Phase 1** | **Data Engineering & SQL Analytics** | PostgreSQL, SQLite, Pandas, SQL CTEs/Window Functions | ✅ **Completed** |
| **Phase 2** | **Executive Dashboard & Retention Simulator** | Streamlit, Plotly, DAX Measures, Feature Analytics | ✅ **Completed** |
| **Phase 3** | **Machine Learning Modelling & Explainability** | Scikit-Learn, XGBoost, SMOTE, SHAP, MLflow | 📅 *Scheduled* |
| **Phase 4** | **API Serving & Production Deployment** | FastAPI, Docker, Pytest, Uvicorn, Cloud Deploy | 📅 *Scheduled* |

---

## 🏗️ Repository Layout

```
churn-insights/
├── data/
│   ├── raw/
│   │   └── bank_customer_churn.csv            # 10,000 raw customer records
│   ├── processed/
│   │   └── bank_customer_churn_cleaned.csv    # Enriched analytical dataset (CLV, tiers)
│   └── churn_analytics.db                     # Embedded SQL database
├── sql/
│   ├── 01_schema_setup.sql                    # DDL, indexes, constraints
│   ├── 02_data_cleaning.sql                   # SQL feature engineering & CLV formula
│   └── 03_business_analysis.sql               # CTEs, window functions & aggregations
├── dashboard/
│   ├── app.py                                 # Interactive 3-Tab Streamlit Web Application
│   └── dax_measures.md                        # Production DAX formulas for Power BI
├── src/
│   ├── database.py                            # Dual PostgreSQL / SQLite connector
│   └── load_data.py                           # Automated ETL & business report runner
├── Dockerfile                                 # Multi-stage production container manifest
├── docker-compose.yml                         # 1-command orchestration config
├── .dockerignore                              # Optimized image build exclusions
├── requirements.txt                           # Locked production dependencies
├── .env.example                               # Database credentials template
└── README.md
```

---

## 💡 Phase 1: Core SQL Business Insights (10,000 Accounts Analyzed)

Running [`src/load_data.py`](file:///e:/PRep/Churn_Pre/src/load_data.py) executes our SQL pipeline on the full dataset, uncovering 5 high-impact business insights:

```
================================================================================
PHASE 1: 5 BUSINESS QUESTIONS - SQL INSIGHTS SUMMARY
================================================================================
```

### 1. Geographic Capital Exposure
*Which markets experience the highest churn rate and how much capital is lost in customer balances?*
- **Germany is the highest-risk market**: Churn rate of **32.44%** (more than double France at 16.15% and Spain at 16.67%).
- **$97,973,915.53** in deposit balances lost in Germany alone, leaking **$1.95M** in annual recurring net interest margin (NIM) and fee revenue.

### 2. Age Demographic Vulnerability
*Which age cohorts and credit score tiers are most prone to churn?*
- **Middle-Aged (45–59)** customers exhibit severe attrition at **49.45%** churn.
- **Young Adults (18–29)** show the strongest natural loyalty with only **7.56%** churn.

### 3. Product Bundling Paradox
*Does cross-selling multiple bank products always improve customer retention?*
- **2 Products is the loyalty sweet spot**: **7.58%** churn rate.
- **1 Product**: Higher baseline churn at **27.71%**.
- **3+ Products indicate severe attrition**: Churn jumps to **82.71%** (3 products) and **100%** (4 products), indicating operational friction or customer fatigue with forced bundles.

### 4. High-Balance Inactivity Penalty
*What is the financial impact when high-balance customers become inactive?*
- Inactive accounts with balances between $100k and $150k churn at **33.49%** vs. **18.39%** for active members.
- Over **$77.14M** in balances leaked specifically from inactive high-balance accounts.

### 5. Customer Lifetime Value (CLV) Defection
*Using Window Functions (`NTILE(10)`), what is the churn exposure across customer value deciles?*
- The top 3 deciles of Customer Lifetime Value account for over **$13.5M in cumulative CLV lost** and **$90.5M in lost deposit base**.

---

## 📊 Phase 2: Interactive Streamlit Analytics Dashboard

Launchable locally or inside a Docker container, the interactive dashboard delivers an executive-level view across 3 tabs:

### 🏛️ Tab 1: Executive Overview & Risk
- **Real-Time KPI Cards**: Total Customers, Portfolio Churn Rate %, Balance at Risk ($), Annual Revenue Lost ($), Cumulative CLV at Risk ($).
- **Geographic Risk Breakdown**: Bar charts comparing churn rate and deposit loss across Germany, France, and Spain.
- **Demographic Heat**: Cross-sectional analysis of age groups and credit tiers.
- **Balance Capital Exposure**: Donut chart detailing capital loss by balance band.

### 🔍 Tab 2: Operational Drill-Down & Behavioral Drivers
- **Product Bundling Curve**: Pinpoints the 2-product loyalty peak and the 3+ product drop-off.
- **The Inactivity Multiplier**: Visualizes active vs. inactive attrition across balance tiers.
- **Tenure Retention Curves**: 10-year longitudinal retention curves by geography.

### 🎯 Tab 3: Retention Simulator & Actionable Watchlist
- **"What-If" ROI Calculator**: Sliders for target churn reduction (e.g., 15%) and retention campaign cost per customer ($50). Computes customers preserved, annual revenue saved, deposits saved, and net ROI %.
- **Prioritized Customer Watchlist**: Interactive, formatted table of top-CLV vulnerable accounts.
- **1-Click CSV Export**: Download the prioritized target list for direct CRM or relationship manager intervention.

### 🎛️ Dynamic Sidebar Filters
- Filter the entire dashboard across Geography, Membership Status, Age Groups, Credit Tiers, and Product Count simultaneously.

---

## 🐳 Docker Deployment Guide

The platform is containerized using a slim Python 3.12 image.

### Option A: Using Docker Compose (Recommended)
```bash
# Build and run the container in the background
docker compose up --build -d

# Check running status
docker compose ps

# View real-time logs
docker compose logs -f

# Stop the container
docker compose down
```

### Option B: Using Pure Docker CLI
```bash
# 1. Build the Docker image
docker build -t bank-churn-platform:latest .

# 2. Run the container exposing the dashboard on port 8501
docker run -d --name bank_churn_app -p 8501:8501 bank-churn-platform:latest

# 3. View container logs
docker logs -f bank_churn_app

# 4. Stop and remove container
docker stop bank_churn_app && docker rm bank_churn_app
```

Once running, access the dashboard at:
👉 **[http://localhost:8501](http://localhost:8501)**

---

## 💻 Local Development Setup (Without Docker)

```bash
# 1. Clone repository
git clone <repo_url>
cd Churn_Pre

# 2. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\activate      # Windows
# source .venv/bin/activate   # Linux / macOS

# 3. Install dependencies
pip install -r requirements.txt

# 4. Execute ETL and SQL analytics pipeline
python src/load_data.py

# 5. Launch the Streamlit dashboard
streamlit run dashboard/app.py
```

---

## 📐 Power BI DAX Formulas Reference

If connecting Power BI to the SQLite or PostgreSQL database, pre-formulated DAX measures are documented in [`dashboard/dax_measures.md`](file:///e:/PRep/Churn_Pre/dashboard/dax_measures.md):
- `Churn Rate %`
- `Balance at Risk ($)`
- `Annual Revenue at Risk ($)`
- `Retention Uplift Potential (15%)`
- `Inactive Churn Penalty Ratio`
- `High-Balance Inactive Vulnerable Count`
