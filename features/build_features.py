import sqlite3
import numpy as np
import pandas as pd
from scipy import stats

DB_PATH = "data_lake/pricing.db"


def build_feature_store():
    conn = sqlite3.connect(DB_PATH)
    query = """
    SELECT
        s.sale_date,
        s.sku_id,
        p.product_name,
        p.category,
        p.unit_cost,
        p.list_price,
        s.units_sold,
        s.selling_price,
        s.promo_flag,
        m.temp_max_c,
        m.precipitation_mm,
        m.is_holiday,
        m.competitor_price
    FROM daily_sales s
    JOIN products p ON s.sku_id = p.sku_id
    JOIN market_signals m
      ON s.sku_id = m.sku_id AND s.sale_date = m.signal_date
    ORDER BY s.sku_id, s.sale_date
    """
    df = pd.read_sql(query, conn)
    df["sale_date"] = pd.to_datetime(df["sale_date"])

    # Calendar & pricing features
    df["day_of_week"] = df["sale_date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["discount_pct"] = (df["list_price"] - df["selling_price"]) / df["list_price"]
    df["comp_price_ratio"] = df["competitor_price"] / df["selling_price"]
    df["unit_margin"] = df["selling_price"] - df["unit_cost"]
    df["total_profit"] = df["unit_margin"] * df["units_sold"]

    # Time-series lag & rolling features per SKU
    df = df.sort_values(["sku_id", "sale_date"]).reset_index(drop=True)
    df["lag_1d_units"] = df.groupby("sku_id")["units_sold"].shift(1)
    df["lag_7d_units"] = df.groupby("sku_id")["units_sold"].shift(7)
    df["rolling_7d_units"] = (
        df.groupby("sku_id")["units_sold"]
        .transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
    )
    df["rolling_7d_price"] = (
        df.groupby("sku_id")["selling_price"]
        .transform(lambda x: x.shift(1).rolling(7, min_periods=1).mean())
    )

    # Drop first 7 days per SKU where lag_7d is null
    model_df = df.dropna(subset=["lag_7d_units"]).copy()
    model_df["sale_date"] = model_df["sale_date"].dt.strftime("%Y-%m-%d")

    # Save Gold feature table to SQLite + CSV
    model_df.to_sql("gold_pricing_features", conn, if_exists="replace", index=False)
    model_df.to_csv("data_lake/gold/pricing_features.csv", index=False)

    # Econometric Log-Log Price Elasticity & T-Test Analysis
    elasticity_rows = []
    for sku, grp in model_df.groupby("sku_id"):
        log_p = np.log(grp["selling_price"])
        log_q = np.log(grp["units_sold"])
        slope, intercept, r_val, p_val, std_err = stats.linregress(log_p, log_q)

        promo_units = grp[grp["promo_flag"] == 1]["units_sold"]
        reg_units = grp[grp["promo_flag"] == 0]["units_sold"]
        _, promo_pval = stats.ttest_ind(promo_units, reg_units, equal_var=False)

        elasticity_rows.append({
            "sku_id": sku,
            "est_elasticity": round(slope, 3),
            "elasticity_pval": round(p_val, 5),
            "promo_lift_pct": round(((promo_units.mean() / reg_units.mean()) - 1) * 100, 1),
            "promo_ttest_pval": round(promo_pval, 5),
        })

    elast_df = pd.DataFrame(elasticity_rows)
    elast_df.to_sql("sku_elasticity_stats", conn, if_exists="replace", index=False)
    conn.close()

    print(f"[Gold Feature Store] Built {len(model_df)} feature rows -> gold_pricing_features")
    print("\n[Econometric Elasticity & Promotional Lift Report]")
    print(elast_df.to_string(index=False))


if __name__ == "__main__":
    build_feature_store()
