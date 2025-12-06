import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (roc_auc_score, accuracy_score, precision_score,
                             recall_score, f1_score, confusion_matrix, brier_score_loss)


def load_data(path, target_col='target', id_col=None):
    df = pd.read_csv(path)
    if id_col and id_col in df.columns:
        ids = df[id_col]
        df = df.drop(columns=[id_col])
    else:
        ids = None
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y, ids


def train_test_split_scaled(X, y, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler


def save_model(obj, path):
    dirpath = os.path.dirname(path)
    os.makedirs(dirpath, exist_ok=True)
    joblib.dump(obj, path)


def load_model(path):
    return joblib.load(path)


def metrics_dict(y_true, y_pred, y_proba):
    m = {}
    m['accuracy'] = accuracy_score(y_true, y_pred)
    m['auc'] = roc_auc_score(y_true, y_proba)
    m['precision'] = precision_score(y_true, y_pred)
    m['recall'] = recall_score(y_true, y_pred)
    m['f1'] = f1_score(y_true, y_pred)
    m['brier'] = brier_score_loss(y_true, y_proba)
    return m