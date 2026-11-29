import sqlite3
from pathlib import Path

Path("data_lake").mkdir(exist_ok=True)
conn = sqlite3.connect("data_lake/pricing.db")
cur = conn.cursor()

cur.executescript("""
DROP TABLE IF EXISTS daily_sales;
DROP TABLE IF EXISTS market_signals;
DROP TABLE IF EXISTS products;

CREATE TABLE products (
    sku_id TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_cost REAL NOT NULL,
    list_price REAL NOT NULL
);

CREATE TABLE daily_sales (
    sale_id INTEGER PRIMARY KEY AUTOINCREMENT,
    sale_date TEXT NOT NULL,
    sku_id TEXT NOT NULL REFERENCES products(sku_id),
    units_sold INTEGER NOT NULL,
    selling_price REAL NOT NULL,
    promo_flag INTEGER DEFAULT 0
);

CREATE TABLE market_signals (
    signal_id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_date TEXT NOT NULL,
    sku_id TEXT NOT NULL REFERENCES products(sku_id),
    temp_max_c REAL,
    precipitation_mm REAL,
    is_holiday INTEGER DEFAULT 0,
    competitor_price REAL
);

INSERT INTO products (sku_id, product_name, category, unit_cost, list_price) VALUES
    ('SKU-101', 'Wireless Noise-Canceling Headphones', 'Electronics', 55.00, 129.99),
    ('SKU-102', 'Smart Fitness Watch', 'Wearables', 40.00, 99.99),
    ('SKU-103', 'Insulated Stainless Water Bottle', 'Lifestyle', 8.50, 24.99),
    ('SKU-104', 'Ergonomic Mechanical Keyboard', 'Accessories', 32.00, 79.99),
    ('SKU-105', 'Organic Cold Brew Coffee Pack', 'Beverages', 6.00, 18.99);
""")

conn.commit()
conn.close()
print("Local SQLite warehouse initialized at data_lake/pricing.db")
