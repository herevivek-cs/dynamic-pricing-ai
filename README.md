# Dynamic Pricing & Demand Forecasting AI

An end-to-end retail pricing and demand forecasting pipeline that ingests live external signals, estimates SKU-level price elasticity, forecasts demand using LightGBM, optimizes gross profit under margin constraints, and serves real-time simulations via FastAPI.

## Architecture & Data Flow

1. **Bronze Ingestion (`ingestion/fetch_pipeline.py`)**: Fetches daily historical weather from the **Open-Meteo Archive API** and public holidays from the **Nager.Date REST API**, archives raw JSON payloads in Hive-partitioned storage (`data_lake/bronze/<source>/dt=YYYY-MM-DD/`), and loads structured sales and market signals into SQLite (`data_lake/pricing.db`).
2. **Silver/Gold Feature Store (`features/build_features.py`)**: Engineers lag demand (`1d`, `7d`), rolling 7-day price/volume baselines, discount depth, competitor price ratios, and gross margins. Runs log-log econometric regression ($\ln Q = \alpha + \beta \ln P$) and Welch's t-tests to quantify price elasticity and promotional lift.
3. **Forecasting & Price Optimization (`models/train_and_optimize.py`)**: Trains a **LightGBM Regressor** on a strict chronological 80/20 split (no temporal data leakage) and runs a constrained profit-maximization grid search:
   $$\max_{P \ge 1.15c} \; (P - c) \cdot \hat{Q}(P, \mathbf{x})$$
4. **Serving & Strategy Copilot (`api/main.py`)**: Exposes REST endpoints (`/api/recommendations`, `/api/simulate`, `/api/copilot`) and an interactive web dashboard for real-time what-if pricing scenarios and Gemini-powered pricing recommendations.

## Key Results (90-Day Multi-SKU Benchmark)

- **Forecast Accuracy**: `12.37% MAPE` (`14.08 MAE`) on chronological holdout data.
- **Estimated Elasticity**: Statistically significant price sensitivity across all 5 SKUs ($\beta \in [-2.95, -4.11], p < 0.001$).
- **Profit Optimization Lift**: `+14.6%` to `+62.1%` projected daily gross profit improvement over baseline pricing.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run full ingestion -> feature engineering -> training -> optimization pipeline
python run_pipeline.py

# Launch FastAPI dashboard & Swagger docs
uvicorn api.main:app --host 127.0.0.1 --port 8000
git init && git add . && git status
