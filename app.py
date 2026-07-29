import streamlit as st
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("logistic_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("🏦 Bankruptcy Prediction System")

st.write("Enter the company's risk factors below.")

industrial_risk = st.selectbox(
    "Industrial Risk",
    [0, 0.5, 1]
)

management_risk = st.selectbox(
    "Management Risk",
    [0, 0.5, 1]
)

financial_flexibility = st.selectbox(
    "Financial Flexibility",
    [0, 0.5, 1]
)

credibility = st.selectbox(
    "Credibility",
    [0, 0.5, 1]
)

competitiveness = st.selectbox(
    "Competitiveness",
    [0, 0.5, 1]
)

operating_risk = st.selectbox(
    "Operating Risk",
    [0, 0.5, 1]
)


if st.button("Predict"):

    data = np.array([[
        industrial_risk,
        management_risk,
        financial_flexibility,
        credibility,
        competitiveness,
        operating_risk
    ]])

    # Scale input
    data_scaled = scaler.transform(data)

    # Prediction
    prediction = model.predict(data_scaled)

    # Probability
    probability = model.predict_proba(data_scaled)[0][1]


    if prediction[0] == 1:
        st.error("⚠️ Company is likely to go BANKRUPT")
    else:
        st.success("✅ Company is likely to remain NON-BANKRUPT")


    st.metric(
        "Bankruptcy Probability",
        f"{probability:.2%}"
    )