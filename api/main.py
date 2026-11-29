import os
import sqlite3
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

DB_PATH = "data_lake/pricing.db"
ARTIFACT_PATH = "artifacts/demand_lgbm.joblib"

app = FastAPI(title="Dynamic Pricing & Demand Forecasting AI", version="1.0.0")
bundle = joblib.load(ARTIFACT_PATH)
model = bundle["model"]
sku_to_code = bundle["sku_to_code"]
FEATURE_COLS = bundle["features"]


class SimulationRequest(BaseModel):
    sku_id: str
    proposed_price: float
    competitor_price: float
    is_holiday: int = 0
    temp_max_c: float = 28.0


class CopilotRequest(BaseModel):
    question: str


def get_conn():
    return sqlite3.connect(DB_PATH)


@app.get("/api/recommendations")
def get_recommendations():
    conn = get_conn()
    recs = pd.read_sql("SELECT * FROM pricing_recommendations ORDER BY sku_id", conn)
    elast = pd.read_sql("SELECT * FROM sku_elasticity_stats ORDER BY sku_id", conn)
    conn.close()
    merged = recs.merge(elast, on="sku_id", how="left")
    return merged.to_dict(orient="records")


@app.post("/api/simulate")
def simulate_price(req: SimulationRequest):
    conn = get_conn()
    df = pd.read_sql(
        "SELECT * FROM gold_pricing_features WHERE sku_id = ? ORDER BY sale_date DESC LIMIT 1",
        conn,
        params=(req.sku_id,),
    )
    conn.close()
    if df.empty:
        raise HTTPException(status_code=404, detail="SKU not found")

    row = df.iloc[0].to_dict()
    cost = float(row["unit_cost"])
    list_p = float(row["list_price"])

    if req.proposed_price <= cost:
        raise HTTPException(status_code=400, detail=f"Proposed price must exceed unit cost (${cost})")

    discount_pct = (list_p - req.proposed_price) / list_p
    promo_flag = 1 if discount_pct >= 0.10 else 0

    features = pd.DataFrame([{
        "sku_code": sku_to_code[req.sku_id],
        "selling_price": req.proposed_price,
        "discount_pct": discount_pct,
        "comp_price_ratio": req.competitor_price / req.proposed_price,
        "promo_flag": promo_flag,
        "temp_max_c": req.temp_max_c,
        "precipitation_mm": float(row["precipitation_mm"]),
        "is_holiday": req.is_holiday,
        "day_of_week": int(row["day_of_week"]),
        "is_weekend": int(row["is_weekend"]),
        "lag_1d_units": float(row["lag_1d_units"]),
        "lag_7d_units": float(row["lag_7d_units"]),
        "rolling_7d_units": float(row["rolling_7d_units"]),
        "rolling_7d_price": float(row["rolling_7d_price"]),
    }])

    pred_units = float(np.maximum(1.0, model.predict(features[FEATURE_COLS])[0]))
    revenue = round(req.proposed_price * pred_units, 2)
    profit = round((req.proposed_price - cost) * pred_units, 2)
    margin_pct = round(((req.proposed_price - cost) / req.proposed_price) * 100, 1)

    return {
        "sku_id": req.sku_id,
        "product_name": row["product_name"],
        "proposed_price": req.proposed_price,
        "predicted_units": round(pred_units, 1),
        "projected_revenue": revenue,
        "projected_profit": profit,
        "gross_margin_pct": margin_pct,
        "auto_promo_triggered": bool(promo_flag),
    }


@app.post("/api/copilot")
def pricing_copilot(req: CopilotRequest):
    conn = get_conn()
    recs = pd.read_sql("SELECT * FROM pricing_recommendations", conn)
    elast = pd.read_sql("SELECT * FROM sku_elasticity_stats", conn)
    conn.close()
    context_table = recs.merge(elast, on="sku_id").to_string(index=False)

    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        try:
            from google import genai
            client = genai.Client(api_key=api_key)
            prompt = (
                "You are an executive Retail Pricing Strategist. Answer the user's question concisely "
                "using ONLY the warehouse optimization data below.\n\n"
                f"DATA:\n{context_table}\n\nQUESTION: {req.question}"
            )
            resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
            return {"source": "gemini-2.5-flash", "answer": resp.text}
        except Exception as e:
            pass

    # Deterministic RAG fallback when GEMINI_API_KEY is not set
    top = recs.sort_values("profit_lift_pct", ascending=False).iloc[0]
    fallback = (
        f"Based on the latest LightGBM optimization run, **{top['sku_id']} ({top['product_name']})** "
        f"offers the highest profit lift (+{top['profit_lift_pct']}%) by adjusting price from "
        f"${top['current_price']} to **${top['optimal_price']}** (against competitor price ${top['comp_price']}), "
        f"generating **${top['opt_profit']}** in daily gross profit."
    )
    return {"source": "warehouse-rag-engine", "answer": fallback}


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return """
<!DOCTYPE html>
<html>
<head>
  <title>Dynamic Pricing & Demand AI</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; max-width: 1050px; margin: 30px auto; padding: 0 20px; background: #0f172a; color: #f8fafc; }
    h1, h2 { color: #38bdf8; }
    .card { background: #1e293b; border-radius: 10px; padding: 20px; margin-bottom: 24px; border: 1px solid #334155; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }
    th, td { padding: 10px; text-align: left; border-bottom: 1px solid #334155; }
    th { color: #94a3b8; }
    .lift { color: #4ade80; font-weight: bold; }
    input, select, button { padding: 10px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #fff; margin-right: 10px; }
    button { background: #0284c7; border: none; cursor: pointer; font-weight: 600; }
    button:hover { background: #0369a1; }
    .grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 15px; }
    .metric { background: #0f172a; padding: 14px; border-radius: 8px; border: 1px solid #334155; }
    .metric span { display: block; font-size: 12px; color: #94a3b8; }
    .metric strong { font-size: 20px; color: #38bdf8; }
  </style>
</head>
<body>
  <h1>Dynamic Pricing & Demand Forecasting Engine</h1>
  <div class="card">
    <h2>1. Optimal SKU Price Recommendations (LightGBM + Elasticity)</h2>
    <table id="rec-table">
      <thead><tr><th>SKU</th><th>Product</th><th>Elasticity</th><th>Comp Price</th><th>Current</th><th>Optimal</th><th>Pred Units</th><th>Opt Profit</th><th>Profit Lift</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <div class="card">
    <h2>2. Interactive What-If Price Simulator</h2>
    <select id="sku">
      <option value="SKU-101">SKU-101 (Headphones)</option>
      <option value="SKU-102">SKU-102 (Smart Watch)</option>
      <option value="SKU-103">SKU-103 (Water Bottle)</option>
      <option value="SKU-104">SKU-104 (Keyboard)</option>
      <option value="SKU-105">SKU-105 (Cold Brew)</option>
    </select>
    <input type="number" id="price" value="95.50" step="0.5" placeholder="Proposed Price ($)" />
    <input type="number" id="comp" value="114.66" step="0.5" placeholder="Competitor Price ($)" />
    <button onclick="runSim()">Simulate Demand & Profit</button>
    <div class="grid" id="sim-out"></div>
  </div>

  <div class="card">
    <h2>3. AI Pricing Strategy Copilot</h2>
    <input type="text" id="q" style="width:65%" value="Which SKU should we reprice first and why?" />
    <button onclick="askCopilot()">Ask Copilot</button>
    <p id="copilot-ans" style="line-height:1.6; color:#e2e8f0; margin-top:14px;"></p>
  </div>

  <script>
    async function loadRecs() {
      const res = await fetch('/api/recommendations');
      const data = await res.json();
      const tbody = document.querySelector('#rec-table tbody');
      tbody.innerHTML = data.map(r => `
        <tr>
          <td><strong>${r.sku_id}</strong></td>
          <td>${r.product_name}</td>
          <td>${r.est_elasticity}</td>
          <td>$${r.comp_price}</td>
          <td>$${r.current_price}</td>
          <td><strong>$${r.optimal_price}</strong></td>
          <td>${r.pred_units}</td>
          <td>$${r.opt_profit}</td>
          <td class="lift">+${r.profit_lift_pct}%</td>
        </tr>`).join('');
    }
    async function runSim() {
      const res = await fetch('/api/simulate', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          sku_id: document.getElementById('sku').value,
          proposed_price: parseFloat(document.getElementById('price').value),
          competitor_price: parseFloat(document.getElementById('comp').value)
        })
      });
      const d = await res.json();
      if (!res.ok) { alert(d.detail); return; }
      document.getElementById('sim-out').innerHTML = `
        <div class="metric"><span>Predicted Demand</span><strong>${d.predicted_units} units</strong></div>
        <div class="metric"><span>Projected Revenue</span><strong>$${d.projected_revenue}</strong></div>
        <div class="metric"><span>Gross Profit</span><strong>$${d.projected_profit}</strong></div>
        <div class="metric"><span>Gross Margin</span><strong>${d.gross_margin_pct}%</strong></div>`;
    }
    async function askCopilot() {
      const res = await fetch('/api/copilot', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question: document.getElementById('q').value})
      });
      const d = await res.json();
      document.getElementById('copilot-ans').innerHTML = `<em>[${d.source}]</em> ${d.answer}`;
    }
    loadRecs(); runSim();
  </script>
</body>
</html>
"""
