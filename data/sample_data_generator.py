import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.db import create_database, get_database_url


def random_date(start: datetime, end: datetime) -> datetime:
    return start + timedelta(days=random.randint(0, (end - start).days))


def generate_customers(n_customers: int = 250) -> pd.DataFrame:
    first_names = ["Amit", "Priya", "Ravi", "Anita", "Sunita", "Karan", "Neha", "Vikram", "Rohit", "Sana"]
    last_names = ["Sharma", "Patel", "Gupta", "Rao", "Kapoor", "Das", "Khan", "Singh", "Agarwal", "Verma"]
    cities = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad", "Kolkata", "Pune", "Jaipur"]
    states = ["Maharashtra", "Delhi", "Karnataka", "Tamil Nadu", "Telangana", "West Bengal", "Rajasthan"]
    genders = ["Male", "Female", "Other"]

    customers = []
    start_date = datetime(2020, 1, 1)
    end_date = datetime(2024, 12, 31)

    for customer_id in range(1, n_customers + 1):
        churned = int(random.random() < 0.22)
        customers.append(
            {
                "customer_id": customer_id,
                "first_name": random.choice(first_names),
                "last_name": random.choice(last_names),
                "gender": random.choice(genders),
                "age": random.randint(18, 70),
                "city": random.choice(cities),
                "state": random.choice(states),
                "join_date": random_date(start_date, end_date).date(),
                "churned": churned,
            }
        )

    return pd.DataFrame(customers)


def generate_subscriptions(customers: pd.DataFrame) -> pd.DataFrame:
    plan_types = ["Basic", "Standard", "Premium", "Family"]
    subscriptions = []

    for idx, customer in customers.iterrows():
        subscriptions.append(
            {
                "subscription_id": idx + 1,
                "customer_id": int(customer["customer_id"]),
                "plan_type": random.choice(plan_types),
                "monthly_fee": round(random.uniform(15, 120), 2),
                "contract_months": random.choice([1, 3, 6, 12]),
                "auto_renew": int(random.random() < 0.75),
            }
        )

    return pd.DataFrame(subscriptions)


def generate_payments(customers: pd.DataFrame) -> pd.DataFrame:
    payment_methods = ["Credit Card", "Debit Card", "UPI", "Net Banking"]
    payment_rows = []
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2024, 12, 31)

    for idx, customer in customers.iterrows():
        for month_offset in range(4):
            payment_rows.append(
                {
                    "payment_id": len(payment_rows) + 1,
                    "customer_id": int(customer["customer_id"]),
                    "payment_date": random_date(start_date, end_date).date(),
                    "amount_paid": round(random.uniform(20, 150), 2),
                    "payment_method": random.choice(payment_methods),
                    "payment_delayed": int(random.random() < 0.18),
                }
            )

    return pd.DataFrame(payment_rows)


def generate_complaints(customers: pd.DataFrame) -> pd.DataFrame:
    complaint_types = ["Billing", "Service Outage", "Connectivity", "Speed", "Customer Support"]
    complaint_rows = []
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2024, 12, 31)

    for idx, customer in customers.iterrows():
        count = random.choices([0, 1, 2], weights=[0.7, 0.2, 0.1])[0]
        for _ in range(count):
            complaint_rows.append(
                {
                    "complaint_id": len(complaint_rows) + 1,
                    "customer_id": int(customer["customer_id"]),
                    "complaint_date": random_date(start_date, end_date).date(),
                    "complaint_type": random.choice(complaint_types),
                    "resolved": int(random.random() < 0.85),
                    "resolution_time_days": random.randint(1, 15),
                }
            )

    return pd.DataFrame(complaint_rows)


def generate_usage(customers: pd.DataFrame) -> pd.DataFrame:
    months = ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06"]
    usage_rows = []
    for idx, customer in customers.iterrows():
        for month in months:
            usage_rows.append(
                {
                    "usage_id": len(usage_rows) + 1,
                    "customer_id": int(customer["customer_id"]),
                    "month_year": month,
                    "minutes_used": random.randint(150, 1500),
                    "data_used_gb": round(random.uniform(2.0, 80.0), 2),
                    "service_calls": random.randint(0, 4),
                }
            )

    return pd.DataFrame(usage_rows)


def insert_sample_data() -> None:
    create_database()
    engine = create_engine(get_database_url(), future=True)

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM usage_statistics"))
        conn.execute(text("DELETE FROM complaints"))
        conn.execute(text("DELETE FROM payments"))
        conn.execute(text("DELETE FROM subscriptions"))
        conn.execute(text("DELETE FROM customers"))

    customers = generate_customers(250)
    subscriptions = generate_subscriptions(customers)
    payments = generate_payments(customers)
    complaints = generate_complaints(customers)
    usage_statistics = generate_usage(customers)

    customers.to_sql("customers", engine, if_exists="append", index=False)
    subscriptions.to_sql("subscriptions", engine, if_exists="append", index=False)
    payments.to_sql("payments", engine, if_exists="append", index=False)
    complaints.to_sql("complaints", engine, if_exists="append", index=False)
    usage_statistics.to_sql("usage_statistics", engine, if_exists="append", index=False)

    print("Sample data inserted into customer churn database.")


if __name__ == "__main__":
    insert_sample_data()
