import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="HeartCare AI",
    page_icon="❤️",
    layout="wide"
)

# Dashboard styling
st.markdown("""
<style>
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stForm"] {
    border: 1px solid #94a3b855;
    border-radius: 20px;
    padding: 1.5rem;
}

[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(100deg, #087f8c, #075985);
    color: white;
    border: none;
    border-radius: 12px;
    min-height: 3.2rem;
    font-weight: 700;
}

[data-testid="stFormSubmitButton"] button:hover {
    background: #075985;
    color: white;
}

[data-testid="stFormSubmitButton"] button p {
    color: white;
}

[data-testid="stAlert"] {
    border-radius: 14px;
}

[data-testid="stMetric"] {
    border: 1px solid #94a3b855;
    border-radius: 14px;
    padding: 1rem;
}

.footer {
    text-align: center;
    color: #8494a7;
    font-size: 14px;
    padding: 1rem;
}
</style>
""", unsafe_allow_html=True)

# Load existing model and preprocessing files
model = joblib.load("knn_heart_model.pkl")
scaler = joblib.load("heart_scaler.pkl")
expected_columns = joblib.load("heart_columns.pkl")

# Heart illustration
heart_svg = """
<svg xmlns="http://www.w3.org/2000/svg"
     viewBox="0 0 300 220">
  <defs>
    <linearGradient id="bg" x1="0%" y1="0%"
                    x2="100%" y2="100%">
      <stop offset="0%" stop-color="#0e7490"/>
      <stop offset="100%" stop-color="#164e63"/>
    </linearGradient>
    <linearGradient id="heart" x1="0%" y1="0%"
                    x2="100%" y2="100%">
      <stop offset="0%" stop-color="#fb7185"/>
      <stop offset="100%" stop-color="#e11d48"/>
    </linearGradient>
  </defs>

  <rect width="300" height="220" rx="24" fill="url(#bg)"/>
  <circle cx="150" cy="110" r="87"
          fill="#ffffff" opacity=".08"/>
  <circle cx="150" cy="110" r="70"
          fill="#ffffff" opacity=".09"/>

  <path d="M150 177
           C130 157 70 120 70 80
           C70 37 120 29 150 66
           C180 29 230 37 230 80
           C230 120 170 157 150 177Z"
        fill="url(#heart)"/>

  <path d="M81 105 H115 L128 83 L144 133
           L163 70 L180 105 H219"
        fill="none" stroke="white" stroke-width="6"
        stroke-linecap="round" stroke-linejoin="round"/>
</svg>
"""

# Dashboard header
header_left, header_right = st.columns([3, 1], gap="large")

with header_left:
    st.caption("HEARTCARE AI  /  HEALTHCARE MACHINE LEARNING")
    st.title("Heart Disease Prediction")
    st.write(
        "Enter clinical measurements to generate a "
        "prediction using the trained KNN model."
    )

with header_right:
    st.image(heart_svg, use_container_width=True)

st.divider()

st.info(
    "Educational demonstration only. This application "
    "does not provide a medical diagnosis."
)

# Patient input form
with st.form("heart_inputs"):
    st.subheader("Patient Assessment")
    st.caption("Complete the clinical inputs, then run the prediction.")

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown("#### 01 · Patient Details")

        age = st.slider("Age (years)", 18, 100, 40)

        sex = st.selectbox("Sex", ["M", "F"])

        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA", "NAP", "TA", "ASY"],
            format_func=lambda x: {
                "ATA": "Atypical Angina",
                "NAP": "Non-Anginal Pain",
                "TA": "Typical Angina",
                "ASY": "Asymptomatic"
            }[x]
        )

        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=80,
            max_value=200,
            value=120
        )

        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            min_value=100,
            max_value=600,
            value=200
        )

    with right:
        st.markdown("#### 02 · Clinical Measurements")

        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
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
            ["Y", "N"],
            format_func=lambda x: "Yes" if x == "Y" else "No"
        )

        oldpeak = st.slider(
            "Oldpeak (ST Depression)",
            0.0, 6.0, 1.0, 0.1
        )

        st_slope = st.selectbox(
            "ST Slope",
            ["Up", "Flat", "Down"]
        )

    st.divider()

    submitted = st.form_submit_button(
        "Analyze Prediction",
        use_container_width=True
    )

# Prediction logic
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

    # Native Streamlit result display
    st.divider()
    st.subheader("Prediction Analysis")

    if prediction == 1:
        st.error("**Positive prediction**")
        st.write(
            "The model predicts the heart disease "
            "positive class for these inputs."
        )
    else:
        st.success("**Negative prediction**")
        st.write(
            "The model predicts the heart disease "
            "negative class for these inputs."
        )

    st.caption(
        "This is an educational model prediction, not a "
        "medical diagnosis. A negative prediction does "
        "not rule out heart disease."
    )

# Copyright footer
st.divider()
st.markdown(
    '<div class="footer">'
    '<strong>HeartCare AI</strong><br>'
    '© 2026 Muhammad Liaqat<br>'
    'Machine Learning · Healthcare Analytics'
    '</div>',
    unsafe_allow_html=True
)
