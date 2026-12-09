
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("titanic_model.joblib")

model = load_model()

st.title("🚢 Titanic Survival Prediction")
st.write("Enter passenger details to predict survival.")

st.subheader("Passenger Details")

pclass = st.select_slider(
    "Passenger Class",
    options=[1, 2, 3],
    value=3
)

sex = st.selectbox("Gender", ["male", "female"])

age = st.slider("Age", 1, 80, 25)

sibsp = st.slider("Number of Siblings/Spouses", 0, 8, 0)

parch = st.slider("Number of Parents/Children", 0, 6, 0)

fare = st.slider("Ticket Fare", 0.0, 520.0, 32.0)

embarked = st.selectbox(
    "Port of Embarkation",
    ["S", "C", "Q"]
)

if st.button("Predict Survival"):
    input_data = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked
    }])

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.success("🎉 Prediction: Passenger may survive!")
    else:
        st.error("Prediction: Passenger may not survive.")

st.caption("This is a practice prediction app, not a real-world prediction.")
