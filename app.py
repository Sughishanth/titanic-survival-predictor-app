
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Features used during model training
FEATURES = ["pclass", "sex", "age", "fare"]

# Load model only once
@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


# Application title
st.title("🚢 Titanic Survival Predictor")

st.write(
    "Enter passenger details below to predict "
    "the probability of survival."
)

st.divider()

# Passenger inputs
st.subheader("Passenger Details")

pclass = st.selectbox(
    "Ticket Class",
    [1, 2, 3]
)

sex = st.radio(
    "Gender",
    ["Female", "Male"],
    horizontal=True
)

age = st.slider(
    "Passenger Age",
    min_value=1,
    max_value=80,
    value=30
)

fare = st.slider(
    "Ticket Fare",
    min_value=0,
    max_value=500,
    value=30
)

st.divider()

# Prediction
if st.button("Predict Survival", type="primary"):

    try:
        model = load_model()

        # Convert gender into numeric value
        sex_value = 1 if sex == "Female" else 0

        # Create input DataFrame
        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        # Generate prediction
        prediction = model.predict(input_data)[0]

        # Generate probability
        probability = model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        st.metric(
            "Survival Probability",
            f"{probability:.2%}"
        )

        if prediction == 1:
            st.success("The model predicts that the passenger survived!")
        else:
            st.error("The model predicts that the passenger did not survive.")

    except FileNotFoundError:
        st.error("Model file is missing. Please add model.joblib.")

    except Exception as e:
        st.error("Unable to generate prediction. Please check the model and inputs.")
        st.caption(str(e))

# Project information
st.divider()

st.caption(
    "This application uses a Machine Learning classifier "
    "trained on the historical Titanic passenger dataset. "
    "It is an educational project, not a reliable prediction "
    "of real-world survival."
)
