import pickle
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from sklearn.preprocessing import StandardScaler
from streamlit_lottie import st_lottie

ROOT = Path(__file__).resolve().parent
LOTTIE_URL = "https://assets3.lottiefiles.com/packages/lf20_0ssane8p.json"

# Each row lists a model feature, its widget label, and its numeric settings or choices.
DIABETES_FIELDS = (
    ("Pregnancies", "Number of pregnancies", {"min_value": 0, "step": 1}),
    ("Glucose", "Glucose level", {"min_value": 0, "step": 1}),
    ("BloodPressure", "Diastolic blood pressure (mm Hg)", {"min_value": 0, "step": 1}),
    ("SkinThickness", "Triceps skin fold thickness (mm)", {"min_value": 0, "step": 1}),
    ("Insulin", "2-hour serum insulin (µU/mL)", {"min_value": 0, "step": 1}),
    ("BMI", "BMI", {"min_value": 0.0, "step": 0.1, "format": "%.1f"}),
    ("DiabetesPedigreeFunction", "Diabetes pedigree function", {"min_value": 0.0, "step": 0.001, "format": "%.3f"}),
    ("Age", "Age (years)", {"min_value": 0, "step": 1}),
)
HEART_FIELDS = (
    ("age", "Age", {"min_value": 0, "max_value": 110, "step": 1}),
    ("sex", "Sex (female=0, male=1)", (0, 1)),
    ("cp", "Chest pain type", (0, 1, 2, 3)),
    ("trestbps", "Resting blood pressure", {"min_value": 0, "step": 1}),
    ("chol", "Serum cholesterol (mg/dL)", {"min_value": 0, "step": 1}),
    ("fbs", "Fasting blood sugar", (0, 1)),
    ("restecg", "Resting electrocardiographic results", (0, 1, 2)),
    ("thalach", "Maximum heart rate achieved", {"min_value": 0, "step": 1}),
    ("exang", "Exercise-induced angina", (0, 1)),
    ("oldpeak", "ST depression induced by exercise", {"step": 0.1, "format": "%.1f"}),
    ("slope", "Slope of the peak exercise ST segment", (0, 1, 2)),
    ("ca", "Major vessels colored by fluoroscopy (dataset code)", (0, 1, 2, 3, 4)),
    ("thal", "Thalassemia (dataset code)", (0, 1, 2, 3)),
)
PARKINSONS_FIELDS = tuple(
    (name, name, {"value": 0.0, "step": 0.000001, "format": "%.6f"})
    for name in (
        "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)", "MDVP:Jitter(%)",
        "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP", "MDVP:Shimmer",
        "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "MDVP:APQ",
        "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "spread1", "spread2", "D2", "PPE",
    )
)
PAGES = {
    "Diabetes Prediction": (
        "Diabetes", "Diabetes/diabetes_model.sav", DIABETES_FIELDS, 3,
        "The person is diabetic", "The person is not diabetic",
    ),
    "Heart Disease Prediction": (
        "Heart Disease", "Heart/heart_disease_model.sav", HEART_FIELDS, 3,
        "The person is having heart disease", "The person does not have any heart disease",
    ),
    "Parkinsons Prediction": (
        "Parkinson's", "Parkinsons/parkinsons_model.sav", PARKINSONS_FIELDS, 5,
        "The person has Parkinson's disease", "The person does not have Parkinson's disease",
    ),
}


@st.cache_resource
def load_model(model_path):
    with (ROOT / model_path).open("rb") as file:
        return pickle.load(file)


@st.cache_resource
def load_diabetes_scaler():
    # The diabetes notebook fits a scaler before training and saves only the classifier.
    features = pd.read_csv(ROOT / "Diabetes/diabetes.csv").drop(columns="Outcome")
    return StandardScaler().fit(features)


def show_home():
    st.title("Multiple Disease Prediction using Machine Learning")
    try:
        response = requests.get(LOTTIE_URL, timeout=3)
        response.raise_for_status()
        animation = response.json()
    except (requests.RequestException, ValueError):
        return
    if isinstance(animation, dict) and "layers" in animation:
        st_lottie(animation, key="hello")


def show_prediction(page):
    disease, model_path, fields, column_count, positive, negative = PAGES[page]
    title = "Parkinson's Disease" if disease == "Parkinson's" else disease
    st.title(f"{title} Prediction using ML")
    columns = st.columns(column_count)
    values = {}
    for index, (name, label, settings) in enumerate(fields):
        with columns[index % column_count]:
            if isinstance(settings, tuple):
                values[name] = st.selectbox(label, settings, key=name)
            else:
                values[name] = st.number_input(label, key=name, **settings)

    if st.button(f"{disease} Test Result"):
        features = pd.DataFrame([values])
        if disease == "Diabetes":
            features = load_diabetes_scaler().transform(features)
        prediction = load_model(model_path).predict(features)[0]
        st.success(positive if prediction == 1 else negative)


selected = st.sidebar.selectbox("Multiple Disease Prediction System", ("Home", *PAGES))
if selected == "Home":
    show_home()
else:
    show_prediction(selected)
