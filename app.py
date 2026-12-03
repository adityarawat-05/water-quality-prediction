import joblib
import pandas as pd
import streamlit as st


FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]

st.set_page_config(
    page_title="Water Potability Predictor",
    page_icon="💧",
    layout="wide",
)
st.title("Water Potability Prediction")
st.caption("AICTE Major Project - Machine Learning Analysis")

model = joblib.load("models/best_model.pkl")

left, right = st.columns([2, 1])
with left:
    st.subheader("Enter water quality measurements")
    defaults = {
        "ph": 7.04, "Hardness": 196.97, "Solids": 20927.83,
        "Chloramines": 7.13, "Sulfate": 333.07,
        "Conductivity": 421.88, "Organic_carbon": 14.22,
        "Trihalomethanes": 66.62, "Turbidity": 3.96,
    }
    values = {}
    for i, feature in enumerate(FEATURES):
        values[feature] = st.number_input(feature, value=float(defaults[feature]), format="%.4f")

with right:
    st.subheader("Prediction")
    if st.button("Predict Potability", use_container_width=True):
        sample = pd.DataFrame([values], columns=FEATURES)
        prediction = int(model.predict(sample)[0])
        if prediction == 1:
            st.success("Predicted Potable")
        else:
            st.error("Predicted Non-potable")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(sample)[0]
            st.progress(float(probabilities[prediction]))
            st.write(f"Confidence for predicted class: {probabilities[prediction]:.2%}")

st.warning(
    "This is an educational machine learning prediction and not an official "
    "drinking-water safety assessment. Use certified laboratory testing."
)
