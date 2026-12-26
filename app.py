import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1100px; padding-top: 2rem; padding-bottom: 3rem;}
.hero {padding: 1.8rem 2rem; border-radius: 18px; background: linear-gradient(115deg,#123047,#176c77); color: white; margin-bottom: 1.5rem;}
.hero h1 {font-size: 2.3rem; margin: 0 0 .4rem; color: white;}
.hero p {margin: 0; color: #d8f2f2; font-size: 1.05rem;}
.eyebrow {font-size: .8rem; letter-spacing: .13em; font-weight: 700; color: #b7e8e6;}
[data-testid="stForm"] {border: 1px solid #81949b55; border-radius: 16px; padding: 1.5rem;}
.stButton button, [data-testid="stFormSubmitButton"] button {border-radius: 10px; font-weight: 600;}
</style>
""", unsafe_allow_html=True)

# Original model, scaler and feature columns (unchanged).
model = joblib.load("knn_heart_model.pkl")
scaler = joblib.load("heart_scaler.pkl")
expected_columns = joblib.load("heart_columns.pkl")

st.markdown("""
<div class="hero">
<div class="eyebrow">MACHINE LEARNING · HEALTHCARE</div>
<h1>❤️ Heart Disease Prediction</h1>
<p>Enter the clinical measurements below to generate a model prediction.</p>
</div>
""", unsafe_allow_html=True)
st.info("Educational ML demonstration only. This is not a medical diagnosis or a substitute for professional advice.")

with st.form("heart_inputs"):
    st.subheader("Patient information")
    left, right = st.columns(2)
    with left:
        age = st.slider("Age", 18, 100, 40)
        sex = st.selectbox("Sex", ["M", "F"])
        chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
        resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
        cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)
    with right:
        fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
        resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
        max_hr = st.slider("Max Heart Rate", 60, 220, 150)
        exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])
        oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
        st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])
    submitted = st.form_submit_button("Predict heart disease risk", use_container_width=True)

if submitted:
    # Original input encoding, scaling and prediction logic.
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }
    input_df = pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected_columns]
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]
    st.subheader("Prediction result")
    if prediction == 1:
        st.error("Model prediction: High risk of heart disease")
    else:
        st.success("Model prediction: Low risk of heart disease")
    st.caption("A low-risk prediction does not rule out heart disease. Consult a qualified healthcare professional for medical assessment.")

st.divider()
st.caption("Heart Disease Prediction · KNN model · Educational project")


st.markdown("""
    <hr>
    <div style="text-align: center; color: gray;">
        © 2026 Muhammad Liaqat | Heart Disease Prediction System
    </div>
""", unsafe_allow_html=True)
