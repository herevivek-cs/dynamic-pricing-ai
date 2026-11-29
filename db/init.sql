CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS products (
    sku_id VARCHAR(20) PRIMARY KEY,
    product_name VARCHAR(100) NOT NULL,
    category VARCHAR(50) NOT NULL,
    base_cost NUMERIC(10, 2) NOT NULL,
    list_price NUMERIC(10, 2) NOT NULL,
    min_margin_pct NUMERIC(5, 2) NOT NULL DEFAULT 0.15
);

CREATE TABLE IF NOT EXISTS daily_sales (
    sale_date DATE NOT NULL,
    sku_id VARCHAR(20) REFERENCES products(sku_id),
    units_sold INT NOT NULL,
    selling_price NUMERIC(10, 2) NOT NULL,
    promo_flag INT NOT NULL DEFAULT 0,
    PRIMARY KEY (sale_date, sku_id)
);

CREATE TABLE IF NOT EXISTS market_signals (
    signal_date DATE NOT NULL,
    sku_id VARCHAR(20) REFERENCES products(sku_id),
    temp_max_c NUMERIC(5, 2),
    precipitation_mm NUMERIC(6, 2),
    is_holiday INT NOT NULL DEFAULT 0,
    competitor_price NUMERIC(10, 2),
    PRIMARY KEY (signal_date, sku_id)
);

CREATE TABLE IF NOT EXISTS pricing_recommendations (
    run_date DATE NOT NULL,
    sku_id VARCHAR(20) REFERENCES products(sku_id),
    predicted_demand NUMERIC(10, 2),
    price_elasticity NUMERIC(8, 4),
    optimal_price NUMERIC(10, 2),
    expected_profit NUMERIC(12, 2),
    PRIMARY KEY (run_date, sku_id)
);

INSERT INTO products (sku_id, product_name, category, base_cost, list_price, min_margin_pct) VALUES
('SKU-101', 'Wireless Noise-Canceling Headphones', 'Electronics', 55.00, 119.99, 0.25),
('SKU-102', 'Smart Fitness Tracker Band', 'Electronics', 22.00, 49.99, 0.20),
('SKU-103', 'Insulated Stainless Water Bottle 1L', 'Home & Kitchen', 8.50, 24.99, 0.30),
('SKU-104', 'Ergonomic Laptop Stand Aluminum', 'Office', 14.00, 39.99, 0.25),
('SKU-105', 'Organic Cold Brew Coffee Concentrate', 'Grocery', 4.20, 12.99, 0.20)
ON CONFLICT (sku_id) DO NOTHING;
