"""SHAP explainability for the gradient-boosted model: global ranking and one per-instance explanation."""
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

import config as C
from models import load_data, make_models, make_pipeline


def main(sample=5000):
    X, y = load_data()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.SEED)
    pipe = make_pipeline(make_models(y)["XGBoost"], X).fit(Xtr, ytr)
    names = pipe.named_steps["prep"].get_feature_names_out()
    Z = pd.DataFrame(pipe.named_steps["prep"].transform(Xte), columns=names).sample(sample, random_state=C.SEED)

    explainer = shap.TreeExplainer(pipe.named_steps["model"])
    sv = explainer.shap_values(Z)
    np.save(C.RESULTS_DIR / "shap_values.npy", sv)
    Z.to_csv(C.RESULTS_DIR / "shap_sample.csv", index=False)

    # global ranking; the four education dummies are summed back into one attribute
    imp = pd.Series(np.abs(sv).mean(axis=0), index=names)
    grouped = imp.groupby(lambda c: "education" if c.startswith("education_") else c).sum()
    ranking = grouped.sort_values(ascending=False).rename("mean_abs_shap").rename_axis("attribute").reset_index()
    ranking.to_csv(C.RESULTS_DIR / "shap_global_ranking.csv", index=False, float_format="%.5f")
    print(ranking.head(10).to_string(index=False))

    # per-instance explanation for the highest-risk respondent in the sample
    i = int(np.argmax(sv.sum(axis=1)))
    inst = pd.DataFrame({"attribute": names, "standardised_value": Z.iloc[i].to_numpy(), "shap": sv[i]})
    inst = inst.reindex(inst["shap"].abs().sort_values(ascending=False).index)
    inst.to_csv(C.RESULTS_DIR / "shap_instance_example.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
