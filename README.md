# 🏦 Bank Customer Churn & Retention Analytics Platform

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.109-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.56-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-SMOTE-red.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-purple.svg)](https://shap.readthedocs.io/)
[![Tests Passing](https://img.shields.io/badge/Pytest-9%2F9_Passed-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An enterprise-grade, end-to-end Machine Learning, Business Intelligence, and API platform built to quantify financial capital at risk, uncover churn behavioral drivers with SHAP, evaluate business cost matrices, and serve real-time predictions for banking relationship managers.

---

## ⚡ Quickstart (Run in 30 Seconds with Docker)

```bash
# Clone
git clone https://github.com/RishikeshPalkar/fintech-churn-prediction-engine.git
cd fintech-churn-prediction-engine

# Run with Docker Compose
docker compose up --build -d

# Web Dashboard:  http://localhost:8501
# API Swagger Docs: http://localhost:8000/docs
```

---

## 📌 Project Milestones & Completion Matrix

| Phase | Milestone | Core Tech Stack | Deliverables | Status |
|---|---|---|---|:---:|
| **Phase 1** | **Data Engineering & SQL Analytics** | PostgreSQL, SQLite, Pandas, Window Functions | Schema DDL, feature engineering, 5 core SQL business queries | ✅ **Completed** |
| **Phase 2** | **Executive Dashboard & Retention Simulator** | Streamlit, Plotly, DAX Measures | 4-tab interactive dashboard, what-if ROI simulator, watchlist CSV export | ✅ **Completed** |
| **Phase 3** | **Production ML & Explainability** | Scikit-Learn, XGBoost, SMOTE, SHAP, Cost Matrix | Model benchmarking, threshold optimization, SHAP beeswarm & bar plots | ✅ **Completed** |
| **Phase 4** | **API Serving & Production Containerization** | FastAPI, Pydantic V2, Docker, Pytest, Uvicorn | REST API (`/predict`, `/predict/batch`), 9/9 unit tests, unified Docker entrypoint | ✅ **Completed** |

---

## 🏗️ Repository Architecture

```
fintech-churn-prediction-engine/
├── data/
│   ├── raw/bank_customer_churn.csv            # 10,000 raw bank customer records
│   ├── processed/bank_customer_churn_cleaned.csv # Enriched analytical dataset (CLV, tiers)
│   └── churn_analytics.db                     # Embedded SQL database
├── sql/
│   ├── 01_schema_setup.sql                    # DDL, indexes, constraints
│   ├── 02_data_cleaning.sql                   # SQL feature engineering & CLV formula
│   └── 03_business_analysis.sql               # CTEs, window functions & aggregations
├── models/
│   ├── best_churn_model.joblib                # Champion XGBoost+SMOTE pipeline artifact
│   ├── benchmark_results.csv                  # Model benchmark comparison table
│   └── benchmark_results.json                 # Machine-readable evaluation metrics
├── dashboard/
│   ├── app.py                                 # 4-Tab Streamlit Web Application
│   ├── dax_measures.md                        # Production DAX formulas for Power BI
│   ├── shap_summary.png                       # SHAP Beeswarm global impact plot
│   └── shap_importance_bar.png                # Top 14 feature importance bar chart
├── api/
│   ├── main.py                                # FastAPI REST service
│   └── schemas.py                             # Pydantic V2 request/response schemas
├── notebooks/
│   └── 02_modeling_and_explainability.ipynb   # Interactive EDA & modeling walkthrough
├── src/
│   ├── database.py                            # Dual PostgreSQL / SQLite connector
│   ├── load_data.py                           # Automated ETL & business report runner
│   ├── features.py                            # Feature derivation & ColumnTransformer
│   └── train.py                               # Model benchmarking, cost matrix, SHAP
├── tests/
│   ├── test_features.py                       # Unit tests for feature derivation
│   ├── test_model.py                          # Tests for model loading & probability bounds
│   └── test_api.py                            # Integration tests for FastAPI endpoints
├── Dockerfile                                 # Multi-stage production container manifest
├── docker-compose.yml                         # 1-command orchestration config
├── entrypoint.sh                              # Unified container launcher (API + Dashboard)
├── requirements.txt                           # Production dependencies
├── .env.example                               # Database credentials template
└── README.md
```

---

## 🤖 Phase 3: Machine Learning Benchmarks & Cost Matrix

Four model configurations were benchmarked using a stratified $80/20$ train/test split. To handle the $3.91:1$ class imbalance, models were trained using algorithm-native class weighting and **SMOTE** (Synthetic Minority Over-sampling Technique).

### Benchmark Comparison Table

| Model | ROC-AUC | PR-AUC | F1 (Default) | Recall (Default) | Cost-Optimal Threshold | Recall @ Optimal | Net Portfolio Savings ($) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **XGBoost + SMOTE** ⭐ | **0.8624** | **0.7176** | **0.6442** | 58.72% | **0.10** | **90.66%** | **+\$228,650** |
| **Random Forest (Weighted)** | 0.8598 | 0.6827 | 0.6154 | 66.83% | 0.11 | 98.77% | +\$206,200 |
| **XGBoost (Weighted)** | 0.8576 | 0.7115 | 0.6100 | 70.52% | 0.10 | 96.56% | +\$169,350 |
| **Logistic Regression** | 0.7887 | 0.5436 | 0.5082 | 68.80% | 0.10 | 99.75% | +\$195,300 |

### 💰 Financial Cost Matrix Optimization
In commercial banking, the cost of a **False Negative** (losing a customer's deposit base and fee revenue $\approx \$1,200$) heavily outweighs the cost of a **False Positive** (a retention outreach incentive or fee discount $\approx \$50$):
$$\text{Expected Cost} = (\text{FN} \times \$1,200) + (\text{FP} \times \$50) - (\text{TP} \times \$800)$$

By lowering the decision threshold from $0.50$ to the cost-optimal point ($0.10$), our model captures **$90.66\%$ of all actual churners**, delivering **\$228,650 in net capital preserved** on the test set alone!

---

## 🧠 Model Explainability with SHAP

TreeExplainer SHAP values explain exactly why customers churn:

1. **Age (Demographics)**: Older/middle-aged customers ($45\text{--}59$) have large positive SHAP values, strongly increasing churn risk.
2. **Number of Products**: Customers holding $3$ or $4$ products show extreme positive SHAP attribution (severe attrition risk), whereas holding $2$ products has a strong protective negative SHAP value.
3. **Geography (Germany)**: Being based in Germany significantly pushes churn risk upward compared to France or Spain.
4. **Active Membership**: Active status (`is_active_member = 1`) consistently drives churn risk down.

SHAP plots are generated and saved at:
- `dashboard/shap_summary.png` (Global Beeswarm Plot)
- `dashboard/shap_importance_bar.png` (Top 14 Feature Ranking)

---

## ⚡ Phase 4: Production FastAPI Service

The REST API provides real-time scoring, batch inference, model health, and metadata endpoints.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health status and loaded model info |
| `GET` | `/model/info` | Champion model metadata, ROC-AUC, PR-AUC, optimal threshold |
| `POST` | `/predict` | Real-time single customer churn risk scoring |
| `POST` | `/predict/batch` | High-throughput batch scoring with risk distribution summary |
| `GET` | `/docs` | Interactive Swagger API documentation |

### Example Request (`POST /predict`)
```json
{
  "credit_score": 650,
  "geography": "Germany",
  "gender": "Female",
  "age": 48,
  "tenure": 4,
  "balance": 115000.00,
  "num_of_products": 3,
  "has_credit_card": 1,
  "is_active_member": 0,
  "estimated_salary": 92000.00
}
```

### Example Response
```json
{
  "churn_prediction": 1,
  "churn_probability": 0.8842,
  "risk_level": "High Risk",
  "recommended_action": "Urgent: Assign Relationship Manager, schedule direct call & offer deposit fee rebate.",
  "clv_estimate": 12940.0
}
```

---

## 🧪 Automated Testing Suite (Pytest)

Run the test suite covering data transformations, model probability boundaries, and API validation:
```bash
pytest tests/ -v
```

```
tests/test_api.py::test_api_health PASSED                                [ 11%]
tests/test_api.py::test_api_model_info PASSED                            [ 22%]
tests/test_api.py::test_single_prediction_valid PASSED                   [ 33%]
tests/test_api.py::test_single_prediction_invalid PASSED                 [ 44%]
tests/test_api.py::test_batch_prediction PASSED                          [ 55%]
tests/test_features.py::test_derive_features PASSED                      [ 66%]
tests/test_features.py::test_preprocessor_transformation PASSED          [ 77%]
tests/test_model.py::test_model_artifact_exists_and_loads PASSED         [ 88%]
tests/test_model.py::test_model_prediction_range PASSED                  [100%]

======================= 9 passed in 7.47s =======================
```

---

## 🐳 Running with Docker

A unified container runs both the **Streamlit Dashboard** and the **FastAPI Service**:

```bash
# Clone
git clone https://github.com/RishikeshPalkar/fintech-churn-prediction-engine.git
cd fintech-churn-prediction-engine

# Run with Docker Compose
docker compose up --build -d

# Web Dashboard:  http://localhost:8501
# API Swagger Docs: http://localhost:8000/docs
```

---

## 💻 Local Quickstart

```bash
# 1. Clone repository
git clone https://github.com/RishikeshPalkar/fintech-churn-prediction-engine.git
cd fintech-churn-prediction-engine

# 2. Setup virtual environment
python -m venv .venv
.\.venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Ingest data & run SQL analysis
python src/load_data.py

# 5. Train & benchmark models
python src/train.py

# 6. Run test suite
pytest tests/ -v

# 7. Launch Streamlit Dashboard
streamlit run dashboard/app.py

# 8. Or launch FastAPI server
uvicorn api.main:app --reload --port 8000
```
