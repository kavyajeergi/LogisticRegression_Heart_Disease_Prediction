from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "heart_logistic_model.joblib"

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("❤️ Heart Disease Prediction")
st.write(
    "Enter the encoded patient details below to see the model's prediction. "
    "This is an educational demonstration, not a medical diagnostic tool."
)

if not MODEL_PATH.exists():
    st.error(
        "Trained model artifact not found. Run `python train_model.py` locally "
        "and add `heart_logistic_model.joblib` to your deployment repository."
    )
    st.stop()

try:
    pipeline = load_model()
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
except Exception as exc:
    st.error(f"Could not load the model artifact: {exc}")
    st.stop()

st.subheader("Patient information")
st.caption(
    "The category choices below are common encodings used by some heart "
    "disease datasets. Confirm them against your own CSV and its data dictionary."
)

with st.form("patient_form"):
    left, right = st.columns(2)

    with left:
        age = st.number_input("Age", min_value=1, max_value=120, value=45)
        sex = st.selectbox("Sex (encoded)", [0, 1])
        cp = st.selectbox("Chest pain type (cp)", [0, 1, 2, 3])
        trestbps = st.number_input(
            "Resting blood pressure (trestbps)",
            min_value=50, max_value=250, value=120
        )
        chol = st.number_input(
            "Cholesterol (chol)", min_value=50, max_value=700, value=200
        )
        fbs = st.selectbox("Fasting blood sugar (fbs)", [0, 1])
        restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2])

    with right:
        thalach = st.number_input(
            "Maximum heart rate (thalach)",
            min_value=40, max_value=250, value=150
        )
        exang = st.selectbox("Exercise-induced angina (exang)", [0, 1])
        oldpeak = st.number_input(
            "Oldpeak", min_value=0.0, max_value=10.0, value=1.0, step=0.1
        )
        slope = st.selectbox("Slope", [0, 1, 2])
        ca = st.selectbox("Number of major vessels (ca)", [0, 1, 2, 3, 4])
        thal = st.selectbox("Thal (encoded)", [0, 1, 2, 3])

    submitted = st.form_submit_button("Predict")

if submitted:
    input_data = pd.DataFrame([{
        "age": age,
        "trestbps": trestbps,
        "chol": chol,
        "thalach": thalach,
        "oldpeak": oldpeak,
        "sex": sex,
        "cp": cp,
        "fbs": fbs,
        "restecg": restecg,
        "exang": exang,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    # Apply the already-fitted training preprocessor; do not fit on new input.
    processed_data = preprocessor.transform(input_data)
    prediction = classifier.predict(processed_data)[0]
    class_probabilities = classifier.predict_proba(processed_data)[0]
    positive_class_index = list(classifier.classes_).index(1)
    positive_probability = class_probabilities[positive_class_index]

    st.subheader("Prediction result")
    st.metric("Model probability for class 1", f"{positive_probability:.1%}")

    if prediction == 1:
        st.warning("The model predicts class 1 (positive).")
    else:
        st.success("The model predicts class 0 (negative).")

    st.info(
        "This result is not a diagnosis or a validated estimate of clinical risk. "
        "Do not use it to make healthcare decisions. Consult a qualified "
        "healthcare professional for assessment."
    )
