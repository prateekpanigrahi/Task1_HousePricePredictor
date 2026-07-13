"""
predict_price_app.py
---------------------
Small Streamlit UI for the Task 1 house price model.

Run it with:
    streamlit run predict_price_app.py

It loads the model + scaler saved by the notebook (house_price_model.pkl) and lets you
type in feature values (or use the defaults) to get an instant predicted median house value.

This is the "(Optional) small UI script to predict on new inputs" bonus deliverable from the
task brief — a nice touch to show a working end-to-end product, not just a notebook.
"""

import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="California House Price Predictor", page_icon="🏠", layout="centered")

st.title("🏠 California House Price Predictor")
st.caption("Task 1 — Linear Regression model trained on the California Housing dataset")


@st.cache_resource
def load_model(path="house_price_model.pkl"):
    with open(path, "rb") as f:
        bundle = pickle.load(f)
    return bundle["model"], bundle["scaler"], bundle["feature_names"]


try:
    model, scaler, feature_names = load_model()
except FileNotFoundError:
    st.error(
        "Couldn't find `house_price_model.pkl`. Run the notebook "
        "`task1_ml_linear_regression.ipynb` first (or the training script) so it saves the "
        "model file in this same folder."
    )
    st.stop()

st.write("Adjust the sliders to describe a block group, and see the model's predicted "
         "median house value update live.")

col1, col2 = st.columns(2)
with col1:
    med_inc = st.slider("Median Income (10k USD)", 0.5, 15.0, 3.87, 0.1)
    house_age = st.slider("Median House Age (years)", 1, 52, 29)
    ave_rooms = st.slider("Average Rooms per Household", 1.0, 15.0, 5.4, 0.1)
    ave_bedrms = st.slider("Average Bedrooms per Household", 0.3, 5.0, 1.1, 0.05)
with col2:
    population = st.slider("Block Population", 3, 10000, 1425)
    ave_occup = st.slider("Average Occupancy", 0.5, 10.0, 3.0, 0.1)
    latitude = st.slider("Latitude", 32.5, 42.0, 35.6, 0.05)
    longitude = st.slider("Longitude", -124.4, -114.3, -119.6, 0.05)

input_df = pd.DataFrame([{
    "MedInc": med_inc,
    "HouseAge": house_age,
    "AveRooms": ave_rooms,
    "AveBedrms": ave_bedrms,
    "Population": population,
    "AveOccup": ave_occup,
    "Latitude": latitude,
    "Longitude": longitude,
}])[feature_names]

scaled = scaler.transform(input_df)
prediction = model.predict(scaled)[0]
prediction = float(np.clip(prediction, 0, None))

st.divider()
st.metric("Predicted Median House Value", f"${prediction * 100000:,.0f}")

with st.expander("See the input row sent to the model"):
    st.dataframe(input_df)

st.caption(
    "Note: this is a baseline linear model for a portfolio/learning task, not a real "
    "valuation tool — predictions are illustrative only."
)
