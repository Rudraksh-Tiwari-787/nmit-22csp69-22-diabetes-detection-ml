"""Inference layer shared by the Streamlit app and the tests.

Turns one questionnaire response into the 24 raw attributes, checks it, scores it with the
selected Logistic Regression pipeline and explains that score with SHAP on the same model.
"""
import joblib
import numpy as np
import pandas as pd
import shap

import config as C

MODEL_DIR = C.ROOT / "models"

EDUCATION = ["No education", "Primary", "Secondary", "Higher"]
ACTIVITY = {"Low": 0, "Moderate": 1, "High": 2}
FREQ = {"Never": 0, "Occasionally": 1, "Weekly": 2, "Daily": 3}
DIET_FIELDS = ["fried_food_freq", "aerated_drinks_freq", "vegetables_freq", "fruits_freq", "pulses_freq",
               "milk_curd_freq"]
BINARY_FIELDS = ["smokes_tobacco", "smokeless_tobacco", "alcohol", "family_history_diabetes", "hypertension"]

# Accepted input ranges = the ranges the models were trained on (src/generate_data.py)
LIMITS = {"age": (18, 79), "height_cm": (135, 195), "bmi": (14, 45), "waist_cm": (50, 140),
          "hip_cm": (60, 150), "waist_hip_ratio": (0.5, 1.4), "sleep_hours": (3, 12), "wealth_index": (1, 5)}

PRETTY = {
    "age": "Age", "sex": "Sex (male)", "residence": "Urban residence", "education": "Education",
    "wealth_index": "Wealth index", "height_cm": "Height", "weight_kg": "Weight", "bmi": "BMI",
    "waist_cm": "Waist", "hip_cm": "Hip", "waist_hip_ratio": "Waist-hip ratio",
    "physical_activity": "Physical activity", "smokes_tobacco": "Smokes tobacco",
    "smokeless_tobacco": "Smokeless tobacco", "alcohol": "Alcohol", "sleep_hours": "Sleep hours",
    "fried_food_freq": "Fried food", "aerated_drinks_freq": "Aerated drinks", "vegetables_freq": "Vegetables",
    "fruits_freq": "Fruits", "pulses_freq": "Pulses", "milk_curd_freq": "Milk / curd",
    "family_history_diabetes": "Family history of diabetes", "hypertension": "Hypertension (self-reported)",
}


def build_record(age, sex, residence, education, wealth_index, height_cm, weight_kg, waist_cm, hip_cm,
                 physical_activity, sleep_hours, diet, smokes_tobacco=False, smokeless_tobacco=False,
                 alcohol=False, family_history_diabetes=False, hypertension=False):
    """One questionnaire response -> validated one-row DataFrame of the 24 raw attributes.

    BMI and waist-hip ratio are derived, never typed in. Raises ValueError on invalid input.
    """
    errors = []
    if sex not in ("Male", "Female"):
        errors.append("Sex must be Male or Female.")
    if residence not in ("Urban", "Rural"):
        errors.append("Residence must be Urban or Rural.")
    if education not in EDUCATION:
        errors.append(f"Education must be one of {EDUCATION}.")
    if physical_activity not in ACTIVITY:
        errors.append(f"Physical activity must be one of {list(ACTIVITY)}.")
    if set(diet) != set(DIET_FIELDS) or any(v not in FREQ for v in diet.values()):
        errors.append(f"Diet needs all six items, each one of {list(FREQ)}.")
    try:
        height_cm, weight_kg, waist_cm, hip_cm, sleep_hours = map(
            float, (height_cm, weight_kg, waist_cm, hip_cm, sleep_hours))
        age, wealth_index = int(age), int(wealth_index)
    except (TypeError, ValueError):
        raise ValueError("Numeric fields must be numbers.")
    if not all(np.isfinite([height_cm, weight_kg, waist_cm, hip_cm, sleep_hours])):
        raise ValueError("Numeric fields must be finite numbers.")

    bmi = weight_kg / (height_cm / 100) ** 2 if height_cm > 0 else float("nan")
    values = {"age": age, "height_cm": height_cm, "bmi": bmi, "waist_cm": waist_cm, "hip_cm": hip_cm,
              "waist_hip_ratio": waist_cm / hip_cm if hip_cm > 0 else float("nan"),
              "sleep_hours": sleep_hours, "wealth_index": wealth_index}
    for k, (lo, hi) in LIMITS.items():
        if not (lo <= values[k] <= hi):
            fmt = ".2f" if k == "waist_hip_ratio" else ".1f"
            errors.append(f"{PRETTY[k]} must be between {lo} and {hi} (got {values[k]:{fmt}}).")
    if errors:
        raise ValueError(" ".join(errors))

    row = {
        "age": age, "sex": sex, "residence": residence, "education": education, "wealth_index": wealth_index,
        "height_cm": round(height_cm, 1), "weight_kg": round(weight_kg, 1), "bmi": round(bmi, 2),
        "waist_cm": round(waist_cm, 1), "hip_cm": round(hip_cm, 1),
        "waist_hip_ratio": round(waist_cm / hip_cm, 3), "physical_activity": ACTIVITY[physical_activity],
        "smokes_tobacco": int(bool(smokes_tobacco)), "smokeless_tobacco": int(bool(smokeless_tobacco)),
        "alcohol": int(bool(alcohol)), "sleep_hours": round(sleep_hours, 1),
        **{k: FREQ[diet[k]] for k in DIET_FIELDS},
        "family_history_diabetes": int(bool(family_history_diabetes)), "hypertension": int(bool(hypertension)),
    }
    return pd.DataFrame([row])[C.RAW_FEATURES]


def encode(raw):
    """Same binary coding as models.load_data: sex Male=1, residence Urban=1."""
    X = raw.copy()
    X["sex"] = (X["sex"] == "Male").astype(int)
    X["residence"] = (X["residence"] == "Urban").astype(int)
    return X


def _versions_match(meta):
    import sklearn
    import xgboost
    v = meta.get("versions", {})
    return v.get("scikit-learn") == sklearn.__version__ and v.get("xgboost") == xgboost.__version__


def load_models(allow_retrain=True):
    """Load the saved pipelines. If they are missing or were saved with a different scikit-learn or
    XGBoost version (pickles are not portable across versions), retrain them from the seeded generator.
    Retraining is deterministic and takes a few seconds. Returns (bundle, source)."""
    sel_path, xgb_path = MODEL_DIR / "selected_model.joblib", MODEL_DIR / "xgboost_model.joblib"
    if sel_path.exists() and xgb_path.exists():
        try:
            sel, xgb = joblib.load(sel_path), joblib.load(xgb_path)
            if _versions_match(sel):
                return {"selected": sel["model"], "xgboost": xgb["model"], "threshold": sel["threshold"],
                        "holdout": sel["holdout"], "features": sel["features"]}, "saved model files"
        except Exception:   # unreadable or incompatible pickle: fall through to retraining
            pass
    if not allow_retrain:
        raise RuntimeError("Saved models missing or incompatible with installed library versions.")
    from export_models import train_models
    from generate_data import generate
    from models import load_data
    if not C.DATA_FILE.exists():
        generate().to_csv(C.DATA_FILE, index=False)
    X, y = load_data()
    b = train_models(X, y)
    return {"selected": b["selected"], "xgboost": b["xgboost"], "threshold": b["threshold"],
            "holdout": b["holdout"], "features": b["features"]}, "retrained at start-up (seed 42)"


def predict(bundle, raw):
    """Risk score from the selected Logistic Regression pipeline and the screening flag."""
    X = encode(raw)[bundle["features"]]
    p = float(bundle["selected"].predict_proba(X)[0, 1])
    return {"risk": p, "positive": p >= bundle["threshold"], "threshold": bundle["threshold"]}


_BACKGROUND = {}


def _background(prep):
    """Mean encoded feature vector of the training cohort: the SHAP baseline for the linear model."""
    key = id(prep)
    if key not in _BACKGROUND:
        from generate_data import generate
        from sklearn.model_selection import train_test_split
        df = generate()
        X = encode(df[C.RAW_FEATURES])
        Xtr, _ = train_test_split(X, test_size=C.TEST_SIZE, stratify=df[C.TARGET], random_state=C.SEED)
        _BACKGROUND[key] = prep.transform(Xtr).mean(axis=0, keepdims=True)
    return _BACKGROUND[key]


def explain(bundle, raw):
    """Per-person SHAP explanation of the risk score itself, i.e. of the selected Logistic Regression
    model (exact linear SHAP against the training-set mean). Education dummies are summed back into one
    attribute. Returns (base_value, DataFrame[attribute, label, value, shap]) sorted by |shap|; base_value
    plus the sum of the SHAP values equals the model's log-odds for this person."""
    X = encode(raw)[bundle["features"]]
    prep, model = bundle["selected"].named_steps["prep"], bundle["selected"].named_steps["model"]
    names = prep.get_feature_names_out()
    explainer = shap.LinearExplainer(model, _background(prep))
    sv = np.asarray(explainer.shap_values(prep.transform(X)))[0]
    s = pd.Series(sv, index=names).groupby(lambda c: "education" if c.startswith("education_") else c).sum()
    shown = raw.iloc[0].to_dict()
    df = pd.DataFrame({"attribute": s.index, "label": [PRETTY[a] for a in s.index],
                       "value": [shown[a] for a in s.index], "shap": s.to_numpy()})
    df = df.reindex(df["shap"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return float(np.ravel(explainer.expected_value)[0]), df
