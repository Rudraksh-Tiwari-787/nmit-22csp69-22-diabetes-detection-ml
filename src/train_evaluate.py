"""Stratified 5-fold cross-validation (Table III) and the 80:20 hold-out evaluation (Table IV, ROC data)."""
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split

import config as C
from models import load_data, make_models, make_pipeline, n_encoded_features, scores

METRICS = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]


def evaluate(pipe, X, y):
    pred = pipe.predict(X)
    return [accuracy_score(y, pred), precision_score(y, pred), recall_score(y, pred), f1_score(y, pred),
            roc_auc_score(y, scores(pipe, X))]


def cross_validate(X, y, models):
    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    rows = []
    for name, model in models.items():
        fold = []
        for tr, te in skf.split(X, y):
            pipe = make_pipeline(clone(model), X).fit(X.iloc[tr], y[tr])
            fold.append(evaluate(pipe, X.iloc[te], y[te]))
        fold = np.array(fold)
        row = {"Model": name}
        for k, m in enumerate(METRICS):
            row[m] = fold[:, k].mean()
            row[m + " SD"] = fold[:, k].std(ddof=1)
        rows.append(row)
        print(f"  CV  {name:<20} acc={row['Accuracy']:.4f} rec={row['Recall']:.4f} "
              f"f1={row['F1-Score']:.4f} auc={row['ROC-AUC']:.4f}")
    return pd.DataFrame(rows)


def hold_out(X, y, models):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.SEED)
    rows, roc = [], {}
    for name, model in models.items():
        pipe = make_pipeline(clone(model), X).fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        s = scores(pipe, Xte)
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
        rows.append({"Model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "Precision": tp / (tp + fp), "Recall": tp / (tp + fn),
                     "Accuracy": (tp + tn) / len(yte), "ROC-AUC": roc_auc_score(yte, s)})
        fpr, tpr, _ = roc_curve(yte, s)
        roc[name] = {"fpr": fpr.round(5).tolist(), "tpr": tpr.round(5).tolist(), "auc": float(rows[-1]["ROC-AUC"])}
        print(f"  HO  {name:<20} TN={tn} FP={fp} FN={fn} TP={tp} auc={rows[-1]['ROC-AUC']:.4f}")
    return pd.DataFrame(rows), roc, len(yte), int(yte.sum())


def main():
    X, y = load_data()
    print(f"{len(X):,} records, {X.shape[1]} raw attributes, {n_encoded_features(X)} encoded features, "
          f"prevalence {100 * y.mean():.2f}%")
    models = make_models(y)

    cv = cross_validate(X, y, models)
    cv.to_csv(C.RESULTS_DIR / "table3_cv_results.csv", index=False, float_format="%.4f")

    ho, roc, n_test, n_pos = hold_out(X, y, models)
    ho.to_csv(C.RESULTS_DIR / "table4_holdout_confusion.csv", index=False, float_format="%.4f")
    json.dump(roc, open(C.RESULTS_DIR / "roc_curves.json", "w"))
    json.dump({"records": len(X), "raw_attributes": X.shape[1], "encoded_features": n_encoded_features(X),
               "prevalence_pct": round(100 * float(y.mean()), 2), "age_min": int(X["age"].min()),
               "age_max": int(X["age"].max()), "holdout_n": n_test, "holdout_positive": n_pos},
              open(C.RESULTS_DIR / "summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
