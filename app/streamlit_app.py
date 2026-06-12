import joblib
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_churn_model.joblib"
DATA_PATH = ROOT / "data" / "cleaned_churn_data.csv"


def load_model() -> object:
    return joblib.load(MODEL_PATH)


def load_sample_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def create_user_input() -> dict:
    st.sidebar.header("Customer profile")
    customer_info = {
        "gender": st.sidebar.selectbox("Gender", ["Male", "Female", "Other"]),
        "age": st.sidebar.slider("Age", 18, 75, 35),
        "city": st.sidebar.selectbox("City", ["Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad", "Kolkata", "Pune", "Jaipur"]),
        "state": st.sidebar.selectbox("State", ["Maharashtra", "Delhi", "Karnataka", "Tamil Nadu", "Telangana", "West Bengal", "Rajasthan"]),
        "plan_type": st.sidebar.selectbox("Plan type", ["Basic", "Standard", "Premium", "Family"]),
        "monthly_fee": st.sidebar.number_input("Monthly fee", min_value=10.0, max_value=200.0, value=55.0, step=1.0),
        "contract_months": st.sidebar.selectbox("Contract length (months)", [1, 3, 6, 12]),
        "auto_renew": st.sidebar.selectbox("Auto renew", [0, 1]),
        "total_payments": st.sidebar.number_input("Total payments", min_value=0.0, max_value=3000.0, value=450.0, step=10.0),
        "average_payment": st.sidebar.number_input("Average payment", min_value=10.0, max_value=250.0, value=75.0, step=1.0),
        "payment_delay_rate": st.sidebar.slider("Payment delay rate", 0.0, 1.0, 0.0, 0.05),
        "payment_count": st.sidebar.number_input("Payment count", min_value=0, max_value=12, value=4, step=1),
        "complaint_count": st.sidebar.selectbox("Complaint count", [0, 1, 2, 3, 4]),
        "unresolved_count": st.sidebar.selectbox("Unresolved complaints", [0, 1, 2, 3]),
        "average_resolution_days": st.sidebar.slider("Avg resolution days", 0, 15, 3),
        "average_minutes": st.sidebar.slider("Avg monthly minutes", 100, 1500, 650),
        "average_data_gb": st.sidebar.slider("Avg monthly data (GB)", 1.0, 100.0, 25.0, step=0.5),
        "average_service_calls": st.sidebar.slider("Avg service calls", 0, 6, 1),
        "usage_records": st.sidebar.slider("Usage records", 1, 10, 6),
        "tenure_months": st.sidebar.slider("Tenure (months)", 0, 60, 18),
    }
    return customer_info


def main() -> None:
    st.set_page_config(page_title="Customer Churn Predictor", layout="wide")
    st.title("Customer Churn Prediction System")
    st.write(
        "Enter customer subscription and usage details to estimate the probability that the customer will churn."
    )

    data = load_sample_data()
    st.sidebar.header("Model insights")
    st.sidebar.write(f"Dataset rows: {len(data)}")
    st.sidebar.write(f"Churn rate: {data['churned'].mean():.2%}")

    model = load_model()
    user_input = create_user_input()

    if st.button("Predict churn"):
        user_df = pd.DataFrame([user_input])
        prediction = model.predict(user_df)[0]
        probability = model.predict_proba(user_df)[0][1]

        st.markdown("## Prediction")
        st.write("**Churn Risk:**", "High" if prediction == 1 else "Low")
        st.write(f"**Churn probability:** {probability:.2%}")

        if probability > 0.6:
            st.warning("This customer has a high risk of churn. Consider retention offers or better service follow-up.")
        else:
            st.success("This customer has a low risk of churn.")

        st.markdown("### Input summary")
        st.json(user_input)

    st.sidebar.markdown("---")
    st.sidebar.write("Use the sidebar to change customer features and view the prediction.")


if __name__ == "__main__":
    main()
