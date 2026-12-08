"""Train and save the two models the demo app uses.

Both are fitted on the same stratified 80 % training split as the hold-out evaluation
(Table IV), so the hold-out figures in the paper describe exactly these saved models.

  selected_model.joblib  Logistic Regression pipeline (the selected screening model)
  xgboost_model.joblib   XGBoost pipeline (used for the per-person SHAP explanation)

Run from the project root:  python src/export_models.py
"""
import json
import platform
import sys

import joblib
import numpy as np
import sklearn
import xgboost
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

import config as C
from models import load_data, make_models, make_pipeline, scores

MODEL_DIR = C.ROOT / "models"
THRESHOLD = 0.5   # class-weighted models: the default 0.5 cut-off gives the paper's recall


def versions():
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__, "numpy": np.__version__}


def train_models(X=None, y=None):
    """Fit the selected LR pipeline and the XGBoost pipeline on the 80 % split. Returns a bundle dict."""
    if X is None:
        X, y = load_data()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.SEED)
    models = make_models(y)
    bundle = {"versions": versions(), "features": list(X.columns), "threshold": THRESHOLD, "holdout": {}}
    for key, name in (("selected", "Logistic Regression"), ("xgboost", "XGBoost")):
        pipe = make_pipeline(models[name], X).fit(Xtr, ytr)
        pred = (scores(pipe, Xte) >= THRESHOLD).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        bundle[key] = pipe
        bundle["holdout"][name] = {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
                                   "recall": tp / (tp + fn), "roc_auc": roc_auc_score(yte, scores(pipe, Xte))}
    return bundle


def save(bundle):
    MODEL_DIR.mkdir(exist_ok=True)
    meta = {"versions": bundle["versions"], "features": bundle["features"], "threshold": bundle["threshold"],
            "holdout": bundle["holdout"]}
    joblib.dump({"model": bundle["selected"], **meta, "name": "Logistic Regression"},
                MODEL_DIR / "selected_model.joblib", compress=3)
    joblib.dump({"model": bundle["xgboost"], **meta, "name": "XGBoost"},
                MODEL_DIR / "xgboost_model.joblib", compress=3)
    json.dump(meta, open(MODEL_DIR / "model_info.json", "w"), indent=2, default=float)


def main():
    bundle = train_models()
    save(bundle)
    for name, h in bundle["holdout"].items():
        print(f"  {name:<20} TN={h['TN']} FP={h['FP']} FN={h['FN']} TP={h['TP']} "
              f"recall={h['recall']:.4f} auc={h['roc_auc']:.4f}")
    print(f"Saved models to {MODEL_DIR}  ({', '.join(f'{k} {v}' for k, v in versions().items())})")


if __name__ == "__main__":
    sys.exit(main())
