import streamlit as st
import numpy as np
import joblib

# Load model
model = joblib.load("model/model.pkl")

st.title("Electricity Theft Detection")

st.write("Enter usage details:")

daily = st.number_input("Daily Usage (kWh)")
prev = st.number_input("Previous Month Usage")
night = st.number_input("Night Usage")
day = st.number_input("Day Usage")
spike = st.selectbox("Spike Detected?", [0, 1])

if st.button("Predict"):
    data = np.array([[daily, prev, night, day, spike]])
    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("Suspicious Usage (Possible Theft)")
    else:
        st.success("Normal Usage")
