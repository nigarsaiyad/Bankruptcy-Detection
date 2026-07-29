import streamlit as st
import joblib
import numpy as np

# Custom Styling
st.markdown("""
<style>

body {
    background-color: #f5f7fb;
}

/* Main title */
h1 {
    color: #0B3D91;
    text-align: center;
    font-size: 42px;
    font-weight: bold;
}

/* Subtitle */
p {
    font-size: 18px;
}

/* Button styling */
.stButton > button {
    width: 100%;
    background-color: #0B3D91;
    color: white;
    font-size: 20px;
    font-weight: bold;
    border-radius: 12px;
    height: 3em;
}

.stButton > button:hover {
    background-color: #1565C0;
    color: white;
}


/* Metric box */
[data-testid="stMetric"] {
    background-color: #E3F2FD;
    border-radius: 15px;
    padding: 15px;
}


/* Select boxes */
div[data-baseweb="select"] {
    background-color: #FFFFFF;
    border-radius: 10px;
}


/* Success message */
.stSuccess {
    background-color: #DFF6DD;
    border-radius: 10px;
}


/* Error message */
.stError {
    background-color: #FFE0E0;
    border-radius: 10px;
}


</style>
""", unsafe_allow_html=True)

# Load model and scaler
model = joblib.load("logistic_model.pkl")
scaler = joblib.load("scaler.pkl")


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