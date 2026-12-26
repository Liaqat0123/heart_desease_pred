import streamlit as st
import pandas as pd
import joblib

# =========================
# Page Configuration
# =========================

st.set_page_config(
    page_title="HeartCare AI",
    page_icon="❤️",
    layout="wide"
)

# =========================
# Professional Dashboard CSS
# =========================

st.markdown("""
<style>

.block-container {
    max-width: 1200px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

[data-testid="stAppViewContainer"] {
    background: #f1f5f9;
    color: #17324d;
}

[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3, p, label {
    color: #17324d;
}

.hero {
    background: linear-gradient(120deg, #09243d, #075b70, #008b91);
    padding: 35px;
    border-radius: 24px;
    box-shadow: 0 12px 30px rgba(0, 65, 85, 0.20);
    margin-bottom: 22px;
}

.hero-tag {
    color: #a5f3fc;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 3px;
}

.hero-title {
    color: white;
    font-size: clamp(30px, 4vw, 52px);
    font-weight: 800;
    line-height: 1.15;
    margin: 14px 0;
}

.hero-description {
    color: #d5f4f6;
    font-size: 17px;
    line-height: 1.6;
}

.section-label {
    font-size: 13px;
    font-weight: 700;
    color: #087f8c;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

[data-testid="stForm"] {
    background: white;
    border: 1px solid #dbe5ed;
    border-radius: 20px;
    padding: 25px;
    box-shadow: 0 5px 20px rgba(15, 40, 60, 0.06);
}

[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #007f86, #005b78);
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 52px;
    font-size: 17px;
    font-weight: 700;
    transition: all 0.2s ease;
}

[data-testid="stFormSubmitButton"] button:hover {
    background: #006b80;
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 5px 15px rgba(0, 100, 120, 0.25);
}

[data-baseweb="select"] > div {
    border-radius: 10px;
}

[data-testid="stNumberInput"] input {
    border-radius: 10px;
}

.result-card {
    padding: 24px;
    border-radius: 18px;
    margin: 15px 0;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 14px;
    padding: 22px 0;
}

</style>
""", unsafe_allow_html=True)

# =========================
# Load Existing Model
# =========================

model = joblib.load("knn_heart_model.pkl")
scaler = joblib.load("heart_scaler.pkl")
expected_columns = joblib.load("heart_columns.pkl")

# =========================
# HeartCare AI Header
# =========================

st.markdown(
    '<div class="hero">'
    '<div class="hero-tag">HEARTCARE AI · HEALTHCARE ML</div>'
    '<div class="hero-title">Heart Disease Prediction</div>'
    '<div class="hero-description">'
    'Machine learning powered clinical prediction dashboard.'
    '</div></div>',
    unsafe_allow_html=True
)

# =========================
# Heart Illustration
# =========================

heart_svg = """
<svg xmlns="http://www.w3.org/2000/svg"
     viewBox="0 0 500 230">

<defs>
    <linearGradient id="heart" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0%" stop-color="#ff6685"/>
        <stop offset="100%" stop-color="#d91d4b"/>
    </linearGradient>
</defs>

<circle cx="250" cy="110" r="98" fill="#dff3f5"/>
<circle cx="250" cy="110" r="80" fill="#c6e8eb"/>

<path d="M250 185
C225 160 155 117 155 70
C155 20 215 15 250 60
C285 15 345 20 345 70
C345 117 275 160 250 185Z"
fill="url(#heart)"/>

<path d="M165 105 H208 L222 82
L240 140 L263 65 L282 105 H335"
fill="none" stroke="white"
stroke-width="7" stroke-linecap="round"
stroke-linejoin="round"/>

</svg>
"""

# =========================
# Dashboard Introduction
# =========================

left_header, right_header = st.columns([2, 1])

with left_header:
    st.markdown(
        '<div class="section-label">CLINICAL DASHBOARD</div>',
        unsafe_allow_html=True
    )
    st.subheader("Patient Risk Assessment")
    st.write(
        "Enter the patient's clinical information below "
        "to generate a machine learning prediction."
    )

with right_header:
    st.image(heart_svg, use_container_width=True)

st.info(
    "Educational ML demonstration only. "
    "Not a substitute for professional medical diagnosis."
)

# =========================
# Patient Input Form
# =========================

with st.form("heart_inputs"):

    st.subheader("Patient Information")
    st.caption("Complete all clinical inputs before prediction.")

    st.divider()

    left, right = st.columns(2, gap="large")

    with left:

        st.markdown("### Personal & Clinical Details")

        age = st.slider(
            "Age (Years)", 18, 100, 40
        )

        sex = st.selectbox(
            "Sex", ["M", "F"]
        )

        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA", "NAP", "TA", "ASY"],
            help="ATA: Atypical angina, NAP: Non-anginal pain, "
                 "TA: Typical angina, ASY: Asymptomatic."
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
            [0, 1],
            help="0 = No, 1 = Yes"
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
        "Analyze Heart Disease Risk",
        use_container_width=True
    )

# =========================
# Existing Prediction Logic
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

    st.divider()
    st.subheader("Prediction Analysis")

    if prediction == 1:

        st.markdown("""
        <div class="result-card"
             style="background:#fff1f2;
                    border:1px solid #fda4af;
                    border-left:6px solid #dc2626;">

            <h2 style="color:#b91c1c;">
                Higher Risk Prediction
            </h2>

            <p style="color:#7f1d1d;">
                The trained model predicts the positive
                heart disease class for these inputs.
            </p>

        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="result-card"
             style="background:#ecfdf5;
                    border:1px solid #86efac;
                    border-left:6px solid #16a34a;">

            <h2 style="color:#15803d;">
                Lower Risk Prediction
            </h2>

            <p style="color:#14532d;">
                The trained model predicts the negative
                heart disease class for these inputs.
            </p>

        </div>
        """, unsafe_allow_html=True)

    st.caption(
        "This result is an educational model prediction, "
        "not a medical diagnosis. A negative prediction "
        "does not rule out heart disease."
    )

# =========================
# Copyright Footer
# =========================

st.divider()

st.markdown("""
<div class="footer">
    <strong>HeartCare AI</strong><br>
    © 2026 Muhammad Liaqat<br>
    Machine Learning · Healthcare Analytics
</div>
""", unsafe_allow_html=True)
