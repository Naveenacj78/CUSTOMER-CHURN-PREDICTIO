from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.db import create_database, get_engine


def load_tables() -> dict[str, pd.DataFrame]:
    engine = get_engine()
    with engine.connect() as conn:
        tables = {
            "customers": pd.read_sql("SELECT * FROM customers", conn),
            "subscriptions": pd.read_sql("SELECT * FROM subscriptions", conn),
            "payments": pd.read_sql("SELECT * FROM payments", conn),
            "complaints": pd.read_sql("SELECT * FROM complaints", conn),
            "usage_statistics": pd.read_sql("SELECT * FROM usage_statistics", conn),
        }
    return tables


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates().copy()

    numeric_columns = [col for col in df.columns if df[col].dtype in ["int64", "float64"] and col != "customer_id"]
    for col in numeric_columns:
        median = df[col].median()
        df[col] = df[col].fillna(median)

    categorical_columns = [col for col in df.columns if df[col].dtype == "object"]
    for col in categorical_columns:
        df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown")

    for col in ["age", "monthly_fee", "contract_months", "amount_paid", "resolution_time_days", "minutes_used", "data_used_gb", "service_calls"]:
        if col in df.columns:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            df[col] = np.clip(df[col], lower, upper)

    return df


def build_dataset_and_save() -> None:
    create_database()
    tables = load_tables()

    payments_agg = (
        tables["payments"]
        .groupby("customer_id")
        .agg(
            total_payments=("amount_paid", "sum"),
            average_payment=("amount_paid", "mean"),
            payment_delay_rate=("payment_delayed", "mean"),
            payment_count=("payment_id", "count"),
        )
        .reset_index()
    )

    complaints_agg = (
        tables["complaints"]
        .groupby("customer_id")
        .agg(
            complaint_count=("complaint_id", "count"),
            unresolved_count=("resolved", lambda x: (x == 0).sum()),
            average_resolution_days=("resolution_time_days", "mean"),
        )
        .reset_index()
    )

    usage_agg = (
        tables["usage_statistics"]
        .groupby("customer_id")
        .agg(
            average_minutes=("minutes_used", "mean"),
            average_data_gb=("data_used_gb", "mean"),
            average_service_calls=("service_calls", "mean"),
            usage_records=("usage_id", "count"),
        )
        .reset_index()
    )

    data = tables["customers"].merge(tables["subscriptions"], on="customer_id", how="left")
    data = data.merge(payments_agg, on="customer_id", how="left")
    data = data.merge(complaints_agg, on="customer_id", how="left")
    data = data.merge(usage_agg, on="customer_id", how="left")

    data["join_date"] = pd.to_datetime(data["join_date"], errors="coerce")
    current_date = pd.Timestamp(datetime.now().date())
    data["tenure_months"] = ((current_date - data["join_date"]).dt.days / 30).astype(int).clip(lower=0)

    data["complaint_count"] = data["complaint_count"].fillna(0)
    data["unresolved_count"] = data["unresolved_count"].fillna(0)
    data["average_resolution_days"] = data["average_resolution_days"].fillna(0)
    data["total_payments"] = data["total_payments"].fillna(0)
    data["average_payment"] = data["average_payment"].fillna(data["monthly_fee"])
    data["payment_delay_rate"] = data["payment_delay_rate"].fillna(0)
    data["average_minutes"] = data["average_minutes"].fillna(0)
    data["average_data_gb"] = data["average_data_gb"].fillna(0)
    data["average_service_calls"] = data["average_service_calls"].fillna(0)
    data["usage_records"] = data["usage_records"].fillna(0)

    data = clean_data(data)

    output_path = Path(__file__).resolve().parents[1] / "data" / "cleaned_churn_data.csv"
    data.to_csv(output_path, index=False)
    print(f"Cleaned dataset saved to {output_path}")
