import streamlit as st
import pandas as pd
import joblib

# =========================
# Page Configuration
# =========================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# =========================
# Professional CSS Styling
# =========================

st.markdown("""
<style>
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stForm"] {
    border: 1px solid #78909c55;
    border-radius: 18px;
    padding: 25px;
}

[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #007f86, #005c70);
    color: white;
    border: none;
    border-radius: 12px;
    font-size: 17px;
    font-weight: 600;
    padding: 12px;
}

[data-testid="stFormSubmitButton"] button:hover {
    background: #005c70;
    color: white;
}

h1, h2, h3 {
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #8799a5;
    padding: 15px;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)

# =========================
# Load Trained Model
# =========================

model = joblib.load("knn_heart_model.pkl")
scaler = joblib.load("heart_scaler.pkl")
expected_columns = joblib.load("heart_columns.pkl")

# =========================
# Heart Illustration
# =========================

heart_svg = """
<svg xmlns="http://www.w3.org/2000/svg"
     viewBox="0 0 240 200">

<circle cx="120" cy="100" r="90"
        fill="#e5f5f7"/>

<circle cx="120" cy="100" r="75"
        fill="#c9e9ed"/>

<path d="M120 163
C100 143 38 102 38 65
C38 23 90 16 120 52
C150 16 202 23 202 65
C202 102 140 143 120 163Z"
fill="#ef476f"/>

<path d="M48 94 H83 L96 73
L110 118 L127 61
L142 94 H190"
fill="none"
stroke="white"
stroke-width="7"
stroke-linecap="round"
stroke-linejoin="round"/>

</svg>
"""

# =========================
# Professional Header
# =========================

header_left, header_right = st.columns([3, 1])

with header_left:
    st.markdown(
        "**MACHINE LEARNING | HEALTHCARE**"
    )

    st.title("Heart Disease Prediction")

    st.markdown(
        "An intelligent machine learning system "
        "for heart disease prediction using "
        "clinical measurements."
    )

with header_right:
    st.image(heart_svg, width=180)

st.divider()

# =========================
# Information Section
# =========================

st.info(
    "Educational ML demonstration only. "
    "This application is not a medical diagnosis "
    "or a substitute for professional medical advice."
)

# =========================
# Patient Information Form
# =========================

with st.form("heart_inputs"):

    st.subheader("Patient Information")

    st.caption(
        "Enter the following clinical measurements "
        "to generate a prediction."
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.markdown("### Personal & Clinical Details")

        age = st.slider(
            "Age",
            18, 100, 40
        )

        sex = st.selectbox(
            "Sex",
            ["M", "F"]
        )

        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA", "NAP", "TA", "ASY"]
        )

        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            80, 200, 120
        )

        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            100, 600, 200
        )

    with right:

        st.markdown("### Medical Measurements")

        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0, 1]
        )

        resting_ecg = st.selectbox(
            "Resting ECG",
            ["Normal", "ST", "LVH"]
        )

        max_hr = st.slider(
            "Maximum Heart Rate",
            60, 220, 150
        )

        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            ["Y", "N"]
        )

        oldpeak = st.slider(
            "Oldpeak (ST Depression)",
            0.0, 6.0, 1.0
        )

        st_slope = st.selectbox(
            "ST Slope",
            ["Up", "Flat", "Down"]
        )

    st.divider()

    submitted = st.form_submit_button(
        "Predict Heart Disease Risk",
        use_container_width=True
    )

# =========================
# Prediction Logic
# =========================

if submitted:

    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingECG_" + resting_ecg: 1,
        "ExerciseAngina_" + exercise_angina: 1,
        "ST_Slope_" + st_slope: 1
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(scaled_input)[0]

    # =========================
    # Prediction Result
    # =========================

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error(
            "Model Prediction: High Risk of Heart Disease"
        )

    else:

        st.success(
            "Model Prediction: Low Risk of Heart Disease"
        )

    st.caption(
        "This is a machine learning prediction, "
        "not a medical diagnosis. A low-risk result "
        "does not rule out heart disease."
    )

# =========================
# Copyright Footer
# =========================

st.divider()

st.markdown("""
<div class="footer">
    © 2026 Muhammad Liaqat
    | Heart Disease Prediction System
    <br>
    Developed using Python, Streamlit & Machine Learning
</div>
""", unsafe_allow_html=True)
