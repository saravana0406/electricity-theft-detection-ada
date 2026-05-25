import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("model/model.pkl")

# Page Config
st.set_page_config(
    page_title="Electricity Theft Detection",
    layout="centered"
)

# Title
st.title("⚡ Electricity Theft Detection System")

st.write(
    "AI-powered smart electricity monitoring system using AdaBoost Machine Learning."
)

st.divider()

# Inputs
st.subheader("Enter Consumer Usage Details")

daily = st.number_input(
    "Daily Usage (kWh)",
    min_value=0.0
)

prev = st.number_input(
    "Previous Month Usage",
    min_value=0.0
)

night = st.number_input(
    "Night Usage",
    min_value=0.0
)

day = st.number_input(
    "Day Usage",
    min_value=0.0
)

spike = st.selectbox(
    "Spike Detected?",
    ["No", "Yes"]
)

# Convert spike value
spike_value = 1 if spike == "Yes" else 0

# Prediction
if st.button("Predict Theft"):

    data = np.array([
        [daily, prev, night, day, spike_value]
    ])

    prediction = model.predict(data)

    st.divider()

    if prediction[0] == 1:
        st.error("⚠ Suspicious Usage Detected (Possible Electricity Theft)")
    else:
        st.success("✅ Normal Electricity Usage")

# Footer
st.caption("Developed using Streamlit + AdaBoost ML")
