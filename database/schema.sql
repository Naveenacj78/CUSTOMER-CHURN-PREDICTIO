-- Database schema for customer churn prediction system
-- Use this script for MySQL or SQLite schema creation.

CREATE TABLE IF NOT EXISTS customers (
    customer_id INTEGER PRIMARY KEY,
    first_name VARCHAR(64),
    last_name VARCHAR(64),
    gender VARCHAR(16),
    age INTEGER,
    city VARCHAR(64),
    state VARCHAR(64),
    join_date DATE,
    churned INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS subscriptions (
    subscription_id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    plan_type VARCHAR(64),
    monthly_fee NUMERIC,
    contract_months INTEGER,
    auto_renew INTEGER,
    FOREIGN KEY(customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE IF NOT EXISTS payments (
    payment_id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    payment_date DATE,
    amount_paid NUMERIC,
    payment_method VARCHAR(32),
    payment_delayed INTEGER,
    FOREIGN KEY(customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE IF NOT EXISTS complaints (
    complaint_id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    complaint_date DATE,
    complaint_type VARCHAR(64),
    resolved INTEGER,
    resolution_time_days INTEGER,
    FOREIGN KEY(customer_id) REFERENCES customers(customer_id)
);

CREATE TABLE IF NOT EXISTS usage_statistics (
    usage_id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    month_year VARCHAR(16),
    minutes_used INTEGER,
    data_used_gb NUMERIC,
    service_calls INTEGER,
    FOREIGN KEY(customer_id) REFERENCES customers(customer_id)
);

-- Sample analytic view for monthly usage summary
CREATE VIEW IF NOT EXISTS monthly_usage_summary AS
SELECT customer_id,
       month_year,
       SUM(minutes_used) AS total_minutes,
       SUM(data_used_gb) AS total_gb,
       SUM(service_calls) AS total_service_calls
FROM usage_statistics
GROUP BY customer_id, month_year;
