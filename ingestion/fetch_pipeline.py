import json
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import requests

DB_PATH = "data_lake/pricing.db"
BRONZE_DIR = Path("data_lake/bronze")


def save_raw_json(payload: dict, source_name: str, run_date: str):
    out_dir = BRONZE_DIR / source_name / f"dt={run_date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "data.json"
    out_file.write_text(json.dumps(payload, indent=2, default=str))
    print(f"[Data Lake] Archived raw payload -> {out_file}")


def fetch_weather_history(start_date: str, end_date: str) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": 18.52,
        "longitude": 73.85,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ["temperature_2m_max", "precipitation_sum"],
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    save_raw_json(data, "open_meteo_weather", end_date)

    daily = data["daily"]
    return pd.DataFrame({
        "signal_date": pd.to_datetime(daily["time"]).date,
        "temp_max_c": daily["temperature_2m_max"],
        "precipitation_mm": daily["precipitation_sum"],
    })


def fetch_holidays(year: int) -> set:
    url = f"https://date.nager.at/api/v3/PublicHolidays/{year}/US"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    holidays = resp.json()
    save_raw_json({"holidays": holidays}, "nager_holidays", str(date.today()))
    return {datetime.strptime(h["date"], "%Y-%m-%d").date() for h in holidays}


def generate_and_load_data(days: int = 90):
    end_dt = date.today() - timedelta(days=2)
    start_dt = end_dt - timedelta(days=days - 1)

    weather_df = fetch_weather_history(str(start_dt), str(end_dt))
    holiday_dates = fetch_holidays(end_dt.year)

    conn = sqlite3.connect(DB_PATH)
    products = pd.read_sql("SELECT * FROM products", conn)
    rng = np.random.default_rng(42)

    elasticities = {"SKU-101": -1.8, "SKU-102": -2.1, "SKU-103": -1.3, "SKU-104": -1.5, "SKU-105": -2.4}
    base_demands = {"SKU-101": 45, "SKU-102": 70, "SKU-103": 110, "SKU-104": 60, "SKU-105": 140}

    sales_rows, signal_rows = [], []

    for _, w_row in weather_df.iterrows():
        cur_date = w_row["signal_date"]
        is_hol = 1 if cur_date in holiday_dates else 0
        is_weekend = 1 if cur_date.weekday() >= 5 else 0
        temp = w_row["temp_max_c"] or 28.0
        precip = w_row["precipitation_mm"] or 0.0

        for _, prod in products.iterrows():
            sku = prod["sku_id"]
            list_p = float(prod["list_price"])

            comp_price = round(list_p * rng.uniform(0.88, 1.12), 2)
            promo = 1 if rng.random() < 0.20 else 0
            discount = rng.uniform(0.10, 0.25) if promo else rng.uniform(0.0, 0.05)
            sell_price = round(list_p * (1 - discount), 2)

            price_ratio = sell_price / list_p
            comp_effect = (comp_price / sell_price) ** 0.6
            demand = (
                base_demands[sku]
                * (price_ratio ** elasticities[sku])
                * comp_effect
                * (1.25 if promo else 1.0)
                * (1.15 if (is_weekend or is_hol) else 1.0)
                * (1.08 if temp > 32 and sku in ["SKU-103", "SKU-105"] else 1.0)
            )
            units = max(1, int(rng.poisson(lam=max(1.0, demand))))

            sales_rows.append({
                "sale_date": str(cur_date),
                "sku_id": sku,
                "units_sold": units,
                "selling_price": sell_price,
                "promo_flag": promo,
            })
            signal_rows.append({
                "signal_date": str(cur_date),
                "sku_id": sku,
                "temp_max_c": round(float(temp), 2),
                "precipitation_mm": round(float(precip), 2),
                "is_holiday": is_hol,
                "competitor_price": comp_price,
            })

    conn.execute("DELETE FROM daily_sales;")
    conn.execute("DELETE FROM market_signals;")
    pd.DataFrame(sales_rows).to_sql("daily_sales", conn, if_exists="append", index=False)
    pd.DataFrame(signal_rows).to_sql("market_signals", conn, if_exists="append", index=False)
    conn.commit()

    summary = pd.read_sql(
        "SELECT sku_id, COUNT(*) AS days, ROUND(AVG(units_sold), 1) AS avg_units, ROUND(AVG(selling_price), 2) AS avg_price FROM daily_sales GROUP BY sku_id ORDER BY sku_id",
        conn,
    )
    conn.close()
    print("\n[Warehouse Summary]")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    generate_and_load_data(days=90)
