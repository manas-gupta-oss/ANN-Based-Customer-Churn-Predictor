import tensorflow as tf
import streamlit as st
import numpy as np
import pandas as pd
import pickle

# ==================================
# PAGE CONFIG
# ==================================
st.set_page_config(
    page_title="Customer Churn Predictor",
    layout="centered"
)

# ==================================
# LOAD MODEL & PREPROCESSORS
# ==================================
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("model.h5")

    with open("label_encoder_gender.pkl", "rb") as f:
        label_encoder_gender = pickle.load(f)

    with open("onehot_encoder_geo.pkl", "rb") as f:
        onehot_encoder_geo = pickle.load(f)

    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, label_encoder_gender, onehot_encoder_geo, scaler


model, label_encoder_gender, onehot_encoder_geo, scaler = load_artifacts()

# ==================================
# TITLE
# ==================================
st.title("📊 Customer Churn Prediction App")

# ==================================
# USER INPUTS
# ==================================
geography = st.selectbox(
    "Geography",
    onehot_encoder_geo.categories_[0]
)

gender = st.selectbox(
    "Gender",
    label_encoder_gender.classes_
)

age = st.slider("Age", 18, 92, 30)
credit_score = st.number_input("Credit Score", 300, 900, 650)
balance = st.number_input("Balance", value=50000.0)
estimated_salary = st.number_input("Estimated Salary", value=60000.0)
tenure = st.slider("Tenure (Years)", 0, 10, 3)
num_of_products = st.slider("Number of Products", 1, 4, 1)
has_cr_card = st.selectbox("Has Credit Card", [0, 1])
is_active_member = st.selectbox("Is Active Member", [0, 1])

# ==================================
# PREPARE INPUT DATA
# ==================================
gender_encoded = label_encoder_gender.transform([gender])[0]

# ⚠️ COLUMN NAMES MUST MATCH TRAINING DATA EXACTLY
input_data = pd.DataFrame({
    "CreditScore": [credit_score],
    "Gender": [gender_encoded],
    "Age": [age],
    "Tenure": [tenure],
    "Balance": [balance],
    "NumOfProducts": [num_of_products],   # ✅ EXACT MATCH
    "HasCrCard": [has_cr_card],            # ✅ EXACT MATCH
    "IsActiveMember": [is_active_member],
    "EstimatedSalary": [estimated_salary]
})

# ==================================
# ONE-HOT ENCODE GEOGRAPHY
# ==================================
geo_encoded = onehot_encoder_geo.transform(
    pd.DataFrame({"Geography": [geography]})
)

geo_encoded_df = pd.DataFrame(
    geo_encoded,
    columns=onehot_encoder_geo.get_feature_names_out(["Geography"])
)

# ==================================
# FINAL INPUT
# ==================================
final_input = pd.concat(
    [input_data.reset_index(drop=True), geo_encoded_df],
    axis=1
)

# ==================================
# SCALE
# ==================================
final_input_scaled = scaler.transform(final_input)

# ==================================
# PREDICTION
# ==================================
if st.button("Predict Churn"):
    prediction = model.predict(final_input_scaled)
    churn_probability = float(prediction[0][0])

    st.subheader("📈 Prediction Result")
    st.write(f"**Churn Probability:** `{churn_probability:.2f}`")

    if churn_probability > 0.5:
        st.error("❌ The customer is likely to churn")
    else:
        st.success("✅ The customer is NOT likely to churn")


