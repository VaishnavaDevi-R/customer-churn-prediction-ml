import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
from src.predict import predict_churn
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Churn Dashboard", layout="wide")

st.title("🚀 Customer Churn Prediction Dashboard")

# Sidebar
st.sidebar.header("Customer Details")

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior = st.sidebar.selectbox("Senior Citizen", [0, 1])
tenure = st.sidebar.slider("Tenure", 0, 72, 12)
monthly = st.sidebar.slider("Monthly Charges", 0.0, 200.0, 50.0)
total = st.sidebar.slider("Total Charges", 0.0, 10000.0, 1000.0)
contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
payment = st.sidebar.selectbox("Payment Method", [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)"
])

input_data = {
    "gender": gender,
    "SeniorCitizen": senior,
    "tenure": tenure,
    "MonthlyCharges": monthly,
    "TotalCharges": total,
    "Contract": contract,
    "PaymentMethod": payment
}

# Prediction
if st.sidebar.button("Predict"):
    pred, prob = predict_churn(input_data)

    st.subheader("📊 Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Churn Probability", f"{prob:.2%}")

    with col2:
        if pred == 1:
            st.error("⚠️ High Risk of Churn")
        else:
            st.success("✅ Customer Likely to Stay")

    st.markdown("---")
    st.subheader("📈 Insight")

    if prob > 0.7:
        st.warning("Immediate retention action required!")
    elif prob > 0.4:
        st.info("Moderate risk customer")
    else:
        st.success("Customer is stable")

# Dataset charts
st.subheader("📊 Dataset Overview")

df = pd.read_csv("data/churn_data.csv")

fig1 = px.histogram(df, x="tenure", title="Tenure Distribution")
st.plotly_chart(fig1, use_container_width=True)

fig2 = px.pie(df, names="Churn", title="Churn Distribution")
st.plotly_chart(fig2, use_container_width=True)