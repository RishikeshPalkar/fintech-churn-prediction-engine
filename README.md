# Bank Customer Churn & Retention Analytics Platform

An enterprise-grade, end-to-end Machine Learning and Business Intelligence solution designed to quantify revenue at risk, identify churn drivers, and deliver actionable retention strategies for banking executives and relationship managers.

---

## 🏗️ Architecture & Project Roadmap

| Phase | Milestone | Tech Stack | Status |
|---|---|---|---|
| **Phase 1** | **Data Engineering & SQL Analytics** | PostgreSQL, SQLite, Pandas, Python | ✅ **Completed** |
| **Phase 2** | **EDA & Power BI Dashboards** | Power BI, DAX, Seaborn, Matplotlib | ⏳ *Next Step* |
| **Phase 3** | **Production ML & Explainability** | Scikit-Learn, XGBoost, SMOTE, SHAP, MLflow | 📅 *Scheduled* |
| **Phase 4** | **API Serving & Deployment** | FastAPI, Docker, Pytest, Uvicorn | 📅 *Scheduled* |

---

## 📁 Repository Structure

```
churn-insights/
├── data/
│   ├── raw/                       # Raw bank customer churn data (10,000 records)
│   ├── processed/                 # Feature-engineered & cleaned analytical dataset
│   └── churn_analytics.db         # Local embedded database engine
├── sql/
│   ├── 01_schema_setup.sql        # Database DDL & indexing
│   ├── 02_data_cleaning.sql       # SQL feature engineering & CLV estimation
│   └── 03_business_analysis.sql   # Advanced CTE & window function business queries
├── notebooks/                     # Exploratory Data Analysis & Modeling notebooks
├── src/
│   ├── database.py                # Dual PostgreSQL / SQLite connection engine
│   ├── load_data.py               # Data pipeline & business metric calculation
│   ├── features.py                # Feature transformation pipelines
│   └── train.py                   # Model training & MLflow tracking
├── api/                           # FastAPI service & Pydantic validation schemas
├── dashboard/                     # Power BI .pbix files, DAX measures & screenshots
├── tests/                         # Unit and integration test suites
├── requirements.txt               # Locked production dependencies
├── Dockerfile                     # Containerization manifest
└── README.md
```

---

## 💡 Phase 1: 5 Core Business Questions & Key Findings

1. **Geographic Capital Exposure**:
   - **Germany** is the highest risk region with a **32.44% churn rate** (twice as high as France at 16.15% and Spain at 16.67%).
   - Total deposit balance lost in Germany alone exceeds **\$97.97M**, with **\$1.95M** in annual recurring net interest and fee revenue lost.
2. **Age Demographic Vulnerability**:
   - Customers aged **45–59 (Middle Age)** experience the highest attrition at **49.45%**, whereas young adults (18–29) exhibit only **7.56%** churn.
3. **Product Bundling Sweet Spot vs. Over-Saturation**:
   - Customers with **2 products** are the most loyal (**7.58% churn**).
   - Customers holding a single product churn at **27.71%**.
   - Customers with **3+ products** experience catastrophic churn (**82.71% for 3 products, 100% for 4 products**), indicating product dissatisfaction, aggressive bundling, or friction.
4. **The High-Balance Inactivity Penalty**:
   - Inactive high-balance accounts ($100k–$150k) churn at **33.49%** vs. **18.39%** for active accounts, leaking over **\$77.14M** in capital.
5. **Customer Lifetime Value (CLV) Defection**:
   - The top 3 deciles of customer lifetime value account for over **\$90.5M in lost deposit balances** and **\$13.5M in cumulative CLV attrition**.

---

## 🚀 Quickstart

### 1. Environment Setup
```bash
# Clone the repository
git clone <repo_url>
cd Churn_Pre

# Setup virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure Database & Ingest Data
Copy `.env.example` to `.env` to configure your PostgreSQL credentials (or proceed with the automatic SQLite fallback engine):
```bash
python src/load_data.py
```
This loads the 10,000 records, computes Customer Lifetime Value (CLV) and demographic segmentation, and outputs the 5 business aggregation queries.
