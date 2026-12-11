import streamlit as st
import pandas as pd
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

cols = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]


@st.cache_resource
def train_model():
    data = pd.read_csv("diabetes.csv")
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    data[zero_cols] = data[zero_cols].replace(0, np.nan)
    X = data[cols]
    y = data["Outcome"]
    model = make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestClassifier(random_state=42))
    model.fit(X, y)
    return model


model = train_model()

st.title("توقع السكر (Diabetes) 🩺")

pregnancies = st.number_input("Pregnancies", 0, 20, 1)
glucose = st.number_input("Glucose", 0, 300, 120)
bp = st.number_input("BloodPressure", 0, 200, 70)
skin = st.number_input("SkinThickness", 0, 100, 20)
insulin = st.number_input("Insulin", 0, 900, 80)
bmi = st.number_input("BMI", 0.0, 70.0, 30.0)
dpf = st.number_input("DiabetesPedigreeFunction", 0.0, 3.0, 0.5)
age = st.number_input("Age", 1, 120, 30)

if st.button("توقع"):
    x = pd.DataFrame([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]], columns=cols)
    pred = model.predict(x)[0]
    st.error("مصاب بالسكر ❌" if pred == 1 else "غير مصاب ✅")
