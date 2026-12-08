"""Preprocessing and the five classifiers, shared by training, ablation and SHAP."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import config as C


def load_data(drop=()):
    """Return X (raw attributes, binaries as 0/1) and y. `drop` removes attributes for the ablation."""
    df = pd.read_csv(C.DATA_FILE)
    X = df[[c for c in C.RAW_FEATURES if c not in drop]].copy()
    if "sex" in X:
        X["sex"] = (X["sex"] == "Male").astype(int)
    if "residence" in X:
        X["residence"] = (X["residence"] == "Urban").astype(int)
    return X, df[C.TARGET].to_numpy()


def make_preprocessor(X):
    """One-hot encode categorical attributes; standardise everything else to zero mean, unit variance."""
    cat = [c for c in C.CATEGORICAL if c in X.columns]
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ], verbose_feature_names_out=False)


def make_models(y):
    """The five classifiers. Class weighting (not SMOTE) handles the imbalance."""
    spw = float((y == 0).sum() / (y == 1).sum())   # XGBoost positive-class scaling factor
    return {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=C.SEED),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", max_depth=8, min_samples_leaf=100,
                                                random_state=C.SEED),
        "SVM (Linear)": LinearSVC(class_weight="balanced", C=1.0, max_iter=5000, random_state=C.SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=20,
                                                n_jobs=-1, random_state=C.SEED),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
                                 n_jobs=-1, random_state=C.SEED),
    }


def make_pipeline(model, X):
    return Pipeline([("prep", make_preprocessor(X)), ("model", model)])


def scores(pipe, X):
    """Continuous score for ROC-AUC: probability if available, otherwise the SVM decision value."""
    if hasattr(pipe, "predict_proba"):
        try:
            return pipe.predict_proba(X)[:, 1]
        except AttributeError:
            pass
    return pipe.decision_function(X)


def n_encoded_features(X):
    return make_preprocessor(X).fit(X).get_feature_names_out().shape[0]
