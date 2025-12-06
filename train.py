# train.py
import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay
)
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from pytorch_tabnet.tab_model import TabNetClassifier
import shap

# ======================
# Paths and config
# ======================
DATA_PATH = "heart.csv"  # dataset must be in project folder
MODELS_DIR = Path("models")
EVAL_DIR = Path("eval_reports")
MODELS_DIR.mkdir(exist_ok=True)
EVAL_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42

# ======================
# Load and preprocess data
# ======================
df = pd.read_csv(DATA_PATH)
target = "target"
X = df.drop(columns=[target])
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, MODELS_DIR / "scaler.joblib")

# ======================
# Evaluation helper
# ======================
def evaluate_model(name, y_true, y_pred, y_proba):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)
    print(f"\n{name} Results -> ACC: {acc:.3f} | AUC: {auc:.3f} | F1: {f1:.3f}")

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.title(f"{name} - Confusion Matrix")
    plt.savefig(EVAL_DIR / f"{name.lower()}_cm.png")
    plt.close()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{name} - ROC Curve")
    plt.legend()
    plt.savefig(EVAL_DIR / f"{name.lower()}_roc.png")
    plt.close()

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc}

# ======================
# 1️⃣ XGBoost
# ======================
print("Training XGBoost...")
xgb = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    random_state=RANDOM_STATE,
    eval_metric="logloss",
)
xgb.fit(X_train_scaled, y_train)
xgb_pred = xgb.predict(X_test_scaled)
xgb_proba = xgb.predict_proba(X_test_scaled)[:, 1]
xgb_metrics = evaluate_model("XGBoost", y_test, xgb_pred, xgb_proba)
joblib.dump(xgb, MODELS_DIR / "xgb_model.joblib")

# --- SHAP explanation (safe version) ---
print("Generating SHAP for XGBoost...")
try:
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X_test_scaled)
except Exception as e:
    print("⚠️ TreeExplainer failed, using generic Explainer:", e)
    explainer = shap.Explainer(xgb.predict, X_test_scaled)
    shap_values = explainer(X_test_scaled)

shap.summary_plot(shap_values, X_test, show=False)
plt.savefig(EVAL_DIR / "xgb_shap.png", bbox_inches="tight")
plt.close()

# ======================
# 2️⃣ CatBoost
# ======================
print("Training CatBoost...")
cat = CatBoostClassifier(
    iterations=800, learning_rate=0.03, depth=6, random_seed=RANDOM_STATE, verbose=0
)
cat.fit(X_train, y_train)
cat_pred = cat.predict(X_test)
cat_proba = cat.predict_proba(X_test)[:, 1]
cat_metrics = evaluate_model("CatBoost", y_test, cat_pred, cat_proba)
cat.save_model(str(MODELS_DIR / "cat_model.cbm"))

print("Generating SHAP for CatBoost...")
try:
    explainer_cat = shap.TreeExplainer(cat)
    shap_values_cat = explainer_cat.shap_values(X_test)
    shap.summary_plot(shap_values_cat, X_test, show=False)
    plt.savefig(EVAL_DIR / "cat_shap.png", bbox_inches="tight")
    plt.close()
except Exception as e:
    print("⚠️ SHAP failed for CatBoost:", e)

# ======================
# 3️⃣ TabNet
# ======================
print("Training TabNet...")
tabnet = TabNetClassifier(seed=RANDOM_STATE, verbose=0)
tabnet.fit(
    X_train.values,
    y_train.values,
    eval_set=[(X_test.values, y_test.values)],
    max_epochs=150,
    patience=15,
    batch_size=256,
    virtual_batch_size=64,
)
tab_pred = tabnet.predict(X_test.values)
tab_proba = tabnet.predict_proba(X_test.values)[:, 1]
tab_metrics = evaluate_model("TabNet", y_test, tab_pred, tab_proba)
tabnet.save_model(str(MODELS_DIR / "tabnet_model.zip"))

fi = pd.DataFrame(
    {"feature": X.columns, "importance": tabnet.feature_importances_}
).sort_values("importance", ascending=False)
sns.barplot(data=fi.head(15), x="importance", y="feature")
plt.title("TabNet Feature Importances (Top 15)")
plt.tight_layout()
plt.savefig(EVAL_DIR / "tabnet_feature_importances.png")
plt.close()

# ======================
# Save results
# ======================
results = {"xgboost": xgb_metrics, "catboost": cat_metrics, "tabnet": tab_metrics}
with open(MODELS_DIR / "metrics_summary.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n✅ Training complete! Models saved in /models and plots in /eval_reports.")
