import streamlit as st
import joblib
import numpy as np

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="AI Bankruptcy Risk Assessment",
    page_icon="🏦",
    layout="wide"
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7FA;
}

/* Gradient Title */
.title {
    font-size:48px;
    font-weight:800;
    text-align:center;
    background: linear-gradient(90deg,#0B3D91,#00C9FF);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
}

/* Subtitle */
.subtitle{
    text-align:center;
    color:#666666;
    font-size:20px;
    margin-bottom:30px;
}

/* Card */
.card{
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 4px 10px rgba(0,0,0,0.15);
}

/* Button */
.stButton>button{
    width:100%;
    background:#0B3D91;
    color:white;
    font-size:18px;
    font-weight:bold;
    border-radius:12px;
    height:55px;
}

.stButton>button:hover{
    background:#1565C0;
    color:white;
}

/* Metric */
[data-testid="stMetric"]{
    background:#EAF3FF;
    padding:15px;
    border-radius:12px;
}

/* Sidebar */
[data-testid="stSidebar"]{
    background:#EAF3FF;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Model
# -----------------------------
model = joblib.load("logistic_model.pkl")
scaler = joblib.load("scaler.pkl")

# -----------------------------
# Header
# -----------------------------
st.markdown(
    "<div class='title'>🏦 AI Bankruptcy Risk Assessment</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='subtitle'>Predict corporate bankruptcy risk using Machine Learning</div>",
    unsafe_allow_html=True
)

# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.header("📋 Company Risk Factors")

industrial_risk = st.sidebar.selectbox(
    "Industrial Risk",
    [0, 0.5, 1]
)

management_risk = st.sidebar.selectbox(
    "Management Risk",
    [0, 0.5, 1]
)

financial_flexibility = st.sidebar.selectbox(
    "Financial Flexibility",
    [0, 0.5, 1]
)

credibility = st.sidebar.selectbox(
    "Credibility",
    [0, 0.5, 1]
)

competitiveness = st.sidebar.selectbox(
    "Competitiveness",
    [0, 0.5, 1]
)

operating_risk = st.sidebar.selectbox(
    "Operating Risk",
    [0, 0.5, 1]
)

# -----------------------------
# Layout
# -----------------------------
left, right = st.columns([1, 1])

# =============================
# LEFT PANEL
# =============================
with left:

    st.markdown("### 📋 Selected Risk Factors")

    st.write(f"**Industrial Risk:** {industrial_risk}")
    st.write(f"**Management Risk:** {management_risk}")
    st.write(f"**Financial Flexibility:** {financial_flexibility}")
    st.write(f"**Credibility:** {credibility}")
    st.write(f"**Competitiveness:** {competitiveness}")
    st.write(f"**Operating Risk:** {operating_risk}")

    predict = st.button("🔍 Analyze Company")

# =============================
# RIGHT PANEL
# =============================
with right:

    if predict:

        data = np.array([[
            industrial_risk,
            management_risk,
            financial_flexibility,
            credibility,
            competitiveness,
            operating_risk
        ]])

        data_scaled = scaler.transform(data)

        prediction = model.predict(data_scaled)

        probability = model.predict_proba(data_scaled)[0][1]

        st.markdown("## 📊 Prediction Result")

        if probability < 0.30:

            st.success("🟢 LOW BANKRUPTCY RISK")

        elif probability < 0.70:

            st.warning("🟠 MODERATE BANKRUPTCY RISK")

        else:

            st.error("🔴 HIGH BANKRUPTCY RISK")

        st.metric(
            "Bankruptcy Probability",
            f"{probability:.2%}"
        )

        st.progress(float(probability))

        if prediction[0] == 1:
            st.error("⚠️ The company is likely to go BANKRUPT.")
        else:
            st.success("✅ The company is likely to remain NON-BANKRUPT.")

# -----------------------------
# Model Performance
# -----------------------------
st.markdown("---")

st.subheader("📈 Model Performance")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Accuracy", "99.2%")
m2.metric("Precision", "98.9%")
m3.metric("Recall", "99.2%")
m4.metric("ROC-AUC", "99.9%")

# -----------------------------
# About Model
# -----------------------------
with st.expander("ℹ️ About This Model"):

    st.write("""
This application predicts the likelihood of corporate bankruptcy using a
**Logistic Regression** machine learning model trained on the
**UCI Qualitative Bankruptcy Dataset**.

### Risk Factors Used

- Industrial Risk
- Management Risk
- Financial Flexibility
- Credibility
- Competitiveness
- Operating Risk

### Technologies

- Python
- Scikit-learn
- Streamlit
- Joblib
- NumPy

This project demonstrates how machine learning can assist in financial risk assessment by classifying companies as **Bankruptcy** or **Non-Bankruptcy** based on qualitative business indicators.
""")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")

st.markdown(
"""
<div style='text-align:center;color:gray;font-size:16px;'>

Developed by <b>Nigar Saiyad</b><br>
Machine Learning | Data Analytics | AI Portfolio Project

</div>
""",
unsafe_allow_html=True
)