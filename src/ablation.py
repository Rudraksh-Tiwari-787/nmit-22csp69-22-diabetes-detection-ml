"""Progressive feature ablation (Table V): withdraw clinically derived attributes in stages.

Each configuration is evaluated with XGBoost under the same stratified 5-fold protocol.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

import config as C
from models import load_data, make_models, make_pipeline, n_encoded_features, scores


def main(model_name="XGBoost"):
    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    rows = []
    for config_name, dropped in C.ABLATION.items():
        X, y = load_data(drop=dropped)
        model = make_models(y)[model_name]
        auc, rec = [], []
        for tr, te in skf.split(X, y):
            pipe = make_pipeline(clone(model), X).fit(X.iloc[tr], y[tr])
            auc.append(roc_auc_score(y[te], scores(pipe, X.iloc[te])))
            rec.append(recall_score(y[te], pipe.predict(X.iloc[te])))
        rows.append({"Configuration": config_name, "Features": n_encoded_features(X),
                     "ROC-AUC": np.mean(auc), "ROC-AUC SD": np.std(auc, ddof=1),
                     "Recall": np.mean(rec), "Recall SD": np.std(rec, ddof=1)})
        print(f"  {config_name:<26} features={rows[-1]['Features']} auc={rows[-1]['ROC-AUC']:.4f} "
              f"recall={rows[-1]['Recall']:.4f}")
    df = pd.DataFrame(rows)
    df["ROC-AUC Loss"] = df["ROC-AUC"].iloc[0] - df["ROC-AUC"]
    df.to_csv(C.RESULTS_DIR / f"table5_ablation_{model_name.split()[0].lower()}.csv", index=False, float_format="%.4f")
    return df


if __name__ == "__main__":
    main("XGBoost")
    main("Logistic Regression")   # supplementary: the selected screening model
