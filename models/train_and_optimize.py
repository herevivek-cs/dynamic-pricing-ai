import json
import sqlite3
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error

DB_PATH = "data_lake/pricing.db"

FEATURE_COLS = [
    "sku_code",
    "selling_price",
    "discount_pct",
    "comp_price_ratio",
    "promo_flag",
    "temp_max_c",
    "precipitation_mm",
    "is_holiday",
    "day_of_week",
    "is_weekend",
    "lag_1d_units",
    "lag_7d_units",
    "rolling_7d_units",
    "rolling_7d_price",
]


def train_and_optimize():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM gold_pricing_features ORDER BY sale_date, sku_id", conn)

    # Encode SKU ID consistently
    sku_categories = sorted(df["sku_id"].unique())
    sku_to_code = {sku: idx for idx, sku in enumerate(sku_categories)}
    df["sku_code"] = df["sku_id"].map(sku_to_code)

    # Chronological 80/20 split by date (prevents temporal data leakage)
    unique_dates = sorted(df["sale_date"].unique())
    split_idx = int(len(unique_dates) * 0.8)
    split_date = unique_dates[split_idx]

    train_df = df[df["sale_date"] < split_date].copy()
    test_df = df[df["sale_date"] >= split_date].copy()

    X_train, y_train = train_df[FEATURE_COLS], train_df["units_sold"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["units_sold"]

    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        random_state=42,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    preds = np.maximum(1.0, model.predict(X_test))
    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)
    mape = mean_absolute_percentage_error(y_test, preds) * 100

    metrics = {
        "split_date": split_date,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "MAPE_pct": round(mape, 2),
    }

    # Save model & metadata to artifacts/
    joblib.dump({"model": model, "sku_to_code": sku_to_code, "features": FEATURE_COLS}, "artifacts/demand_lgbm.joblib")
    with open("artifacts/model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("[ML Model Evaluation - Chronological Holdout]")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Run Profit-Maximization Grid Search on the latest day's market state per SKU
    latest_date = df["sale_date"].max()
    latest_df = df[df["sale_date"] == latest_date].copy()

    recommendations = []
    for _, row in latest_df.iterrows():
        cost = float(row["unit_cost"])
        list_p = float(row["list_price"])
        cur_p = float(row["selling_price"])
        comp_p = float(row["competitor_price"])

        # Candidate price grid: at least 15% margin above cost up to 105% of list price
        min_p = round(cost * 1.15, 2)
        max_p = round(list_p * 1.05, 2)
        candidate_prices = np.linspace(min_p, max_p, 60)

        sim_rows = pd.DataFrame([row[FEATURE_COLS].to_dict()] * len(candidate_prices))
        sim_rows["selling_price"] = candidate_prices
        sim_rows["discount_pct"] = (list_p - candidate_prices) / list_p
        sim_rows["comp_price_ratio"] = comp_p / candidate_prices
        sim_rows["promo_flag"] = (sim_rows["discount_pct"] >= 0.10).astype(int)

        pred_units = np.maximum(1.0, model.predict(sim_rows[FEATURE_COLS]))
        expected_profits = (candidate_prices - cost) * pred_units

        best_idx = int(np.argmax(expected_profits))
        opt_price = round(float(candidate_prices[best_idx]), 2)
        opt_units = round(float(pred_units[best_idx]), 1)
        opt_profit = round(float(expected_profits[best_idx]), 2)

        # Baseline profit at current price
        cur_row = pd.DataFrame([row[FEATURE_COLS].to_dict()])
        cur_units = float(np.maximum(1.0, model.predict(cur_row[FEATURE_COLS])[0]))
        cur_profit = round((cur_p - cost) * cur_units, 2)
        lift_pct = round(((opt_profit - cur_profit) / max(1.0, cur_profit)) * 100, 1)

        recommendations.append({
            "sku_id": row["sku_id"],
            "product_name": row["product_name"],
            "unit_cost": cost,
            "comp_price": comp_p,
            "current_price": cur_p,
            "optimal_price": opt_price,
            "pred_units": opt_units,
            "cur_profit": cur_profit,
            "opt_profit": opt_profit,
            "profit_lift_pct": lift_pct,
        })

    rec_df = pd.DataFrame(recommendations)
    rec_df.to_sql("pricing_recommendations", conn, if_exists="replace", index=False)
    conn.close()

    print(f"\n[Profit-Maximizing Price Recommendations for {latest_date}]")
    print(rec_df[["sku_id", "unit_cost", "comp_price", "current_price", "optimal_price", "pred_units", "opt_profit", "profit_lift_pct"]].to_string(index=False))


if __name__ == "__main__":
    train_and_optimize()
