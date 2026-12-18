from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent

SEX_MAP = {"Male": "M", "Female": "F"}
CHEST_PAIN_MAP = {
    "Typical angina": "TA",
    "Atypical angina": "ATA",
    "Non-anginal pain": "NAP",
    "Asymptomatic": "ASY",
}
REST_ECG_MAP = {
    "Normal": "Normal",
    "ST-T wave abnormality": "ST",
    "Left ventricular hypertrophy": "LVH",
}
EXERCISE_ANGINA_MAP = {"Yes": "Y", "No": "N"}
ST_SLOPE_MAP = {
    "Upsloping": "Up",
    "Flat": "Flat",
    "Downsloping": "Down",
}


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "KNN_heart_model.pkl")
    scaler = joblib.load(BASE_DIR / "heart_scaler.pkl")
    expected_columns = joblib.load(BASE_DIR / "Heart_columns.pkl")
    return model, scaler, expected_columns


st.set_page_config(page_title="Heart disease prediction", page_icon=":material/cardiology:")

model, scaler, expected_columns = load_artifacts()

st.title("Heart disease prediction")
st.markdown(
    "Enter clinical measurements below to estimate the likelihood of heart disease "
    "using a K-nearest neighbors (KNN) classifier. This tool is for educational purposes "
    "only and is not a medical diagnosis."
)

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age (years)", 20, 100, 50)
        sex = st.selectbox("Sex", list(SEX_MAP.keys()))
        chest_pain_type = st.selectbox("Chest pain type", list(CHEST_PAIN_MAP.keys()))
        resting_blood_pressure = st.slider("Resting blood pressure (mm Hg)", 80, 200, 120)
        cholesterol = st.slider("Cholesterol (mg/dl)", 80, 610, 200)
        fasting_blood_sugar = st.selectbox("Fasting blood sugar > 120 mg/dl", ["No", "Yes"])
    with col2:
        rest_ecg = st.selectbox("Resting electrocardiographic results", list(REST_ECG_MAP.keys()))
        max_heart_rate = st.slider("Maximum heart rate achieved (bpm)", 60, 220, 150)
        exercise_induced_angina = st.selectbox(
            "Exercise-induced angina", list(EXERCISE_ANGINA_MAP.keys())
        )
        oldpeak = st.slider(
            "Oldpeak (ST depression induced by exercise)", -3.0, 6.5, 1.0, step=0.1
        )
        st_slope = st.selectbox("Slope of peak exercise ST segment", list(ST_SLOPE_MAP.keys()))

    submitted = st.form_submit_button("Predict", type="primary", width="stretch")

if submitted:
    raw_data = {
        "Age": age,
        "RestingBP": resting_blood_pressure,
        "Cholesterol": cholesterol,
        "FastingBS": 1 if fasting_blood_sugar == "Yes" else 0,
        "MaxHR": max_heart_rate,
        "Oldpeak": oldpeak,
        "Sex_" + SEX_MAP[sex]: 1,
        "ChestPainType_" + CHEST_PAIN_MAP[chest_pain_type]: 1,
        "RestingECG_" + REST_ECG_MAP[rest_ecg]: 1,
        "ExerciseAngina_" + EXERCISE_ANGINA_MAP[exercise_induced_angina]: 1,
        "ST_Slope_" + ST_SLOPE_MAP[st_slope]: 1,
    }

    input_df = pd.DataFrame([raw_data])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)
    prediction = int(model.predict(scaled_input)[0])
    probability = float(model.predict_proba(scaled_input)[0][1])

    if prediction == 1:
        st.error(
            f"The model predicts an elevated likelihood of heart disease "
            f"(estimated probability: {probability:.0%}). Please consult a healthcare "
            "professional for further evaluation.",
            title="Higher predicted risk",
        )
    else:
        st.success(
            f"The model predicts a lower likelihood of heart disease "
            f"(estimated probability: {probability:.0%}). However, please consult a "
            "healthcare professional for a comprehensive assessment.",
            title="Lower predicted risk",
        )
