#!/usr/bin/env bash
set -e

echo "Starting Fintech Bank Customer Churn Platform..."

# Start FastAPI background microservice
echo "Starting FastAPI on port 8000..."
uvicorn api.main:app --host 0.0.0.0 --port 8000 &

# Start Streamlit foreground dashboard
echo "Starting Streamlit Dashboard on port 8501..."
exec streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
