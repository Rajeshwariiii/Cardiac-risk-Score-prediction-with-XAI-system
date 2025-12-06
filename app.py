# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import json

st.set_page_config(page_title="Heart Disease Risk Predictor", layout="wide")

MODELS_DIR = Path("models")
EVAL_DIR = Path("eval_reports")

# -----------------------------
# Load models
# -----------------------------
@st.cache_resource
def load_models():
    models = {}
    models["scaler"] = joblib.load(MODELS_DIR / "scaler.joblib")
    models["xgb"] = joblib.load(MODELS_DIR / "xgb_model.joblib")

    try:
        import catboost
        cat = catboost.CatBoostClassifier()
        cat.load_model(str(MODELS_DIR / "cat_model.cbm"))
        models["cat"] = cat
    except Exception:
        models["cat"] = None

    try:
        from pytorch_tabnet.tab_model import TabNetClassifier
        tab = TabNetClassifier()
        tab.load_model(str(MODELS_DIR / "tabnet_model.zip"))
        models["tabnet"] = tab
    except Exception:
        models["tabnet"] = None

    # load feature names from scaler if possible
    try:
        models["features"] = list(models["scaler"].feature_names_in_)
    except Exception:
        models["features"] = None

    return models


models = load_models()

# -----------------------------
# UI Title
# -----------------------------
st.title("❤️ Heart Disease Risk Prediction System")

st.markdown("""
This predictive tool estimates your **heart disease risk** using **three trained machine learning models**:
**XGBoost**, **CatBoost**, and **TabNet**.
Enter your health parameters below to get personalized predictions.
""")

# -----------------------------
# Input fields
# -----------------------------
st.subheader("Hi! Enter Patient Details")


if models["features"] is not None:
    feature_names = models["features"]
else:
    
    feature_names = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal"
    ]

cols = st.columns(3)
inputs = {}

for i, feat in enumerate(feature_names):
    with cols[i % 3]:
        inputs[feat] = st.number_input(feat, value=0.0, format="%.2f")

# -----------------------------
# Prediction section
# -----------------------------
if st.button("🔍 Predict Risk"):
    x = pd.DataFrame([inputs])
    
    x = x[feature_names]
    scaler = models["scaler"]
    x_scaled = scaler.transform(x)

    results = {}
    xgb_pred = models["xgb"].predict_proba(x_scaled)[:, 1][0]
    results["XGBoost"] = xgb_pred

    if models["cat"]:
        cat_pred = models["cat"].predict_proba(x)[:, 1][0]
        results["CatBoost"] = cat_pred

    if models["tabnet"]:
        tab_pred = models["tabnet"].predict_proba(x.values)[:, 1][0]
        results["TabNet"] = tab_pred

    avg_risk = np.mean(list(results.values()))

    st.markdown("## 🧠 Model Predictions")
    for model, score in results.items():
        st.metric(f"{model} Risk Probability", f"{score:.3f}")

    st.divider()
    st.metric("🩺 Average Risk (All Models)", f"{avg_risk:.3f}")

    if avg_risk < 0.33:
        st.success("✅ Low Risk")
    elif avg_risk < 0.66:
        st.warning("⚠️ Moderate Risk")
    else:
        st.error("🚨 High Risk")

# -----------------------------
# Model Evaluation Explorer
# -----------------------------
st.divider()
st.subheader("📊 Model Evaluation Explorer")

# Load metrics summary if available
metrics_file = MODELS_DIR / "metrics_summary.json"
if metrics_file.exists():
    with open(metrics_file) as f:
        metrics_data = json.load(f)
else:
    metrics_data = {}

model_choice = st.selectbox(
    "Select a model to view evaluation metrics:",
    ["XGBoost", "CatBoost", "TabNet"],
)

lower_key = model_choice.lower()

if metrics_data.get(lower_key):
    st.json(metrics_data[lower_key])

roc_path = EVAL_DIR / f"{lower_key}_roc.png"
cm_path = EVAL_DIR / f"{lower_key}_cm.png"
shap_path = EVAL_DIR / f"{lower_key}_shap.png"
feat_path = EVAL_DIR / "tabnet_feature_importances.png"

cols2 = st.columns(2)
with cols2[0]:
    if roc_path.exists():
        st.image(str(roc_path), caption=f"{model_choice} ROC Curve", use_container_width=True)
    elif feat_path.exists() and lower_key == "tabnet":
        st.image(str(feat_path), caption="TabNet Feature Importances", use_container_width=True)
with cols2[1]:
    if cm_path.exists():
        st.image(str(cm_path), caption=f"{model_choice} Confusion Matrix", use_container_width=True)
    elif shap_path.exists():
        st.image(str(shap_path), caption=f"{model_choice} SHAP Summary", use_container_width=True)

st.sidebar.info("⚕️ Use this demo for educational/research purposes only.")
