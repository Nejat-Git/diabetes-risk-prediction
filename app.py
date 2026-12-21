import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import shap
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Diabetes Risk Prediction",
    page_icon="🩺",
    layout="wide"
)

# Locate project files whether they are in the repository root or Models/Data folders.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def find_file(filename, folders=("",)):
    for folder in folders:
        candidate = os.path.join(BASE_DIR, folder, filename)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"Could not find {filename}. Checked: "
        + ", ".join(os.path.join(BASE_DIR, folder, filename) for folder in folders)
    )

MODEL_PATH = find_file("adaboost_final.pkl", ("", "Models", "models"))
DATA_PATH = find_file("diabetes.csv", ("", "Data", "data"))

FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_background_data(path):
    data = pd.read_csv(path)
    missing = [name for name in FEATURE_NAMES if name not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return data[FEATURE_NAMES].sample(
        n=min(40, len(data)), random_state=42
    ).reset_index(drop=True)

model = load_model()
background = load_background_data(DATA_PATH)

def predict_positive_probability(values):
    """Return class-1 probabilities for SHAP's KernelExplainer."""
    frame = pd.DataFrame(values, columns=FEATURE_NAMES)
    return model.predict_proba(frame)[:, 1]

@st.cache_resource
def load_shap_explainer(_model, background_frame):
    # The model pipeline includes its preprocessing, so explain the full pipeline.
    return shap.KernelExplainer(
        predict_positive_probability,
        background_frame.to_numpy()
    )

explainer = load_shap_explainer(model, background)

def normalize_shap_values(values):
    """Normalize SHAP output to a 2-D (rows, features) array."""
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        # Some SHAP versions return (rows, features, outputs).
        values = values[:, :, -1]
    if values.ndim == 1:
        values = values.reshape(1, -1)
    return values

# Application heading
st.title("🩺 Diabetes Risk Prediction")
st.markdown(
    "### An educational machine learning application using the AdaBoost algorithm."
)
st.caption(
    "SHAP explanations describe how the trained model arrived at a prediction; "
    "they do not change the model or improve its predictive accuracy."
)
st.divider()

st.subheader("Enter the patient information")

with st.form("diabetes_form"):
    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, step=1, value=2)
        glucose = st.number_input("Glucose", min_value=0.0, value=120.0)
        blood_pressure = st.number_input("Blood Pressure", min_value=0.0, value=70.0)
        skin_thickness = st.number_input("Skin Thickness", min_value=0.0, value=25.0)

    with col2:
        insulin = st.number_input("Insulin", min_value=0.0, value=80.0)
        bmi = st.number_input("BMI", min_value=0.0, value=28.5)
        diabetes_pedigree = st.number_input(
            "Diabetes Pedigree Function", min_value=0.0, value=0.45
        )
        age = st.number_input("Age", min_value=1, step=1, value=35)

    submitted = st.form_submit_button(
        "Predict Diabetes Risk", use_container_width=True
    )

if submitted:
    input_data = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": diabetes_pedigree,
        "Age": age,
    }], columns=FEATURE_NAMES)

    probability = float(model.predict_proba(input_data)[0][1])
    risk_score = max(0, min(5, int(probability * 5 + 0.5)))

    risk_labels = {
        0: "Very Low Risk",
        1: "Low Risk",
        2: "Lower-Intermediate Risk",
        3: "Upper-Intermediate Risk",
        4: "High Risk",
        5: "Very High Risk",
    }

    st.divider()
    st.subheader("Prediction Results")
    result_col1, result_col2, result_col3 = st.columns(3)
    result_col1.metric("Risk Score", f"{risk_score} / 5")
    result_col2.metric("Risk Level", risk_labels[risk_score])
    result_col3.metric("Model Probability", f"{probability * 100:.2f}%")

    st.info(
        "This is an educational machine learning prediction, not a medical diagnosis. "
        "The 0–5 score is a simple conversion of model probability and is not a "
        "clinically validated risk scale. Consult a qualified healthcare professional "
        "for medical advice."
    )

    st.divider()
    st.subheader("Individual SHAP Explanation")
    st.write(
        "The chart shows how each input feature contributes to this model prediction. "
        "Positive SHAP values push the model output higher; negative values push it lower."
    )

    with st.spinner("Calculating the individual SHAP explanation..."):
        individual_values = explainer.shap_values(
            input_data.to_numpy(), nsamples=100
        )
        individual_values = normalize_shap_values(individual_values)[0]

    individual_df = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "SHAP value": individual_values,
    })
    individual_df["Absolute SHAP value"] = individual_df["SHAP value"].abs()
    individual_df = individual_df.sort_values("Absolute SHAP value")

    fig, ax = plt.subplots(figsize=(9, 5))
    bar_colors = [
        "#d95f5f" if value > 0 else "#4c78a8"
        for value in individual_df["SHAP value"]
    ]
    ax.barh(individual_df["Feature"], individual_df["SHAP value"], color=bar_colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (model output contribution)")
    ax.set_title("Feature contributions for this prediction")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Red bars indicate positive contributions and blue bars indicate negative "
        "contributions. These are model contributions, not medical causes."
    )

st.divider()
st.subheader("Global SHAP Feature Importance")
st.write(
    "This chart summarizes the average absolute SHAP contribution for each feature "
    "across a sample of records from the dataset. Larger values indicate greater "
    "influence on the model output in this sample."
)

@st.cache_data(show_spinner="Calculating global SHAP feature importance...")
def calculate_global_importance(_explainer, sample_frame):
    values = _explainer.shap_values(sample_frame.to_numpy(), nsamples=100)
    values = normalize_shap_values(values)
    return np.mean(np.abs(values), axis=0)

global_sample = pd.read_csv(DATA_PATH)[FEATURE_NAMES].sample(
    n=min(20, len(pd.read_csv(DATA_PATH))), random_state=42
).reset_index(drop=True)

global_importance = calculate_global_importance(explainer, global_sample)
global_df = pd.DataFrame({
    "Feature": FEATURE_NAMES,
    "Mean absolute SHAP value": global_importance,
}).sort_values("Mean absolute SHAP value", ascending=True)

fig_global, ax_global = plt.subplots(figsize=(9, 5))
ax_global.barh(
    global_df["Feature"],
    global_df["Mean absolute SHAP value"],
    color="#4c78a8",
)
ax_global.set_xlabel("Mean absolute SHAP value")
ax_global.set_title("Global feature importance (20-record sample)")
fig_global.tight_layout()
st.pyplot(fig_global)
plt.close(fig_global)

st.caption(
    "Global importance describes model behavior on the selected dataset sample. "
    "It does not establish causation or clinical importance."
)

st.divider()
st.caption("Diabetes Risk Prediction | AdaBoost Machine Learning Project")
