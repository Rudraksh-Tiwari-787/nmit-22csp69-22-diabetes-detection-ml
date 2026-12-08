"""Streamlit demo: non-invasive diabetes risk screening with a per-person SHAP explanation.

Run from the project root:   streamlit run app/app.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402
import predict as P  # noqa: E402

st.set_page_config(page_title="Non-invasive Diabetes Risk Screening", page_icon="🩺", layout="wide")


@st.cache_resource(show_spinner="Loading models...")
def get_models():
    return P.load_models()


bundle, source = get_models()

st.title("Early Diabetes Risk Screening: questionnaire only")
st.caption("No blood test, no lab values. Logistic Regression (the selected model) trained on a synthetic "
           "100,000-record NFHS-5-schema cohort. This is a demonstration of the research framework, "
           "not a medical diagnosis.")

with st.sidebar:
    st.header("Model")
    lr = bundle["holdout"]["Logistic Regression"]
    st.metric("Hold-out recall (LR)", f"{lr['recall']:.4f}")
    st.metric("Hold-out ROC-AUC (LR)", f"{lr['roc_auc']:.4f}")
    st.caption(f"Threshold {bundle['threshold']}. Models: {source}.")

tab_pred, tab_res, tab_about = st.tabs(["Risk calculator", "Experimental results", "About"])

with tab_pred:
    with st.form("questionnaire"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.subheader("Demographics")
            age = st.number_input("Age (years)", 18, 79, 45, 1)
            sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
            residence = st.radio("Residence", ["Urban", "Rural"], horizontal=True)
            education = st.selectbox("Education", P.EDUCATION, index=2)
            wealth = st.select_slider("Wealth index (1 poorest, 5 richest)", [1, 2, 3, 4, 5], 3)
        with c2:
            st.subheader("Body measurements")
            height = st.number_input("Height (cm)", 135.0, 195.0, 162.0, 0.5)
            weight = st.number_input("Weight (kg)", 25.0, 170.0, 65.0, 0.5)
            waist = st.number_input("Waist (cm)", 50.0, 140.0, 85.0, 0.5)
            hip = st.number_input("Hip (cm)", 60.0, 150.0, 95.0, 0.5)
        with c3:
            st.subheader("Lifestyle")
            activity = st.selectbox("Physical activity", list(P.ACTIVITY), index=1)
            sleep = st.slider("Sleep (hours per night)", 3.0, 12.0, 7.0, 0.5)
            smokes = st.checkbox("Smokes tobacco")
            smokeless = st.checkbox("Uses smokeless tobacco")
            alcohol = st.checkbox("Drinks alcohol")
            st.subheader("History")
            family = st.checkbox("Family history of diabetes")
            htn = st.checkbox("Told by a doctor you have high blood pressure")
        with c4:
            st.subheader("Diet (how often)")
            defaults = {"fried_food_freq": "Weekly", "aerated_drinks_freq": "Occasionally",
                        "vegetables_freq": "Daily", "fruits_freq": "Weekly", "pulses_freq": "Daily",
                        "milk_curd_freq": "Daily"}
            diet = {k: st.select_slider(P.PRETTY[k], list(P.FREQ), v, key=k) for k, v in defaults.items()}
        submitted = st.form_submit_button("Predict risk", type="primary")

    if submitted:
        try:
            raw = P.build_record(age, sex, residence, education, wealth, height, weight, waist, hip, activity,
                                 sleep, diet, smokes, smokeless, alcohol, family, htn)
        except ValueError as e:
            st.error(f"Please correct the input: {e}")
            st.stop()
        out = P.predict(bundle, raw)
        base, contrib = P.explain(bundle, raw)

        a, b = st.columns([1, 2])
        with a:
            st.metric("Risk score", f"{out['risk']:.0%}")
            st.write(f"BMI {raw['bmi'].iloc[0]:.1f}, waist-hip ratio {raw['waist_hip_ratio'].iloc[0]:.2f}")
            if out["positive"]:
                st.error("Screen POSITIVE: refer for a confirmatory blood test (fasting glucose or HbA1c).")
            else:
                st.success("Screen negative at the default threshold.")
            st.caption("The model is class-weighted, so the score ranks risk; it is not a calibrated "
                       "probability.")
        with b:
            st.markdown("**Why? Top factors for this person (SHAP, XGBoost)**")
            top = contrib.head(10).iloc[::-1]
            fig, ax = plt.subplots(figsize=(6, 3.8))
            ax.barh([f"{l} = {v}" for l, v in zip(top["label"], top["value"])], top["shap"],
                    color=["#c0392b" if s > 0 else "#2471a3" for s in top["shap"]])
            ax.axvline(0, color="grey", lw=0.8)
            ax.set_xlabel("Contribution to risk (log-odds): red raises, blue lowers")
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)

with tab_res:
    tables = [("Table III: stratified 5-fold cross-validation", "table3_cv_results.csv"),
              ("Table IV: 20% hold-out confusion matrices", "table4_holdout_confusion.csv"),
              ("Table V: progressive ablation (XGBoost)", "table5_ablation_xgboost.csv"),
              ("Table V (supplementary): progressive ablation (Logistic Regression)",
               "table5_ablation_logistic.csv")]
    for title, f in tables:
        if (C.RESULTS_DIR / f).exists():
            st.subheader(title)
            st.dataframe(pd.read_csv(C.RESULTS_DIR / f), hide_index=True)
    figs = sorted(C.FIGURES_DIR.glob("*.png"))
    cols = st.columns(2)
    for i, f in enumerate(figs):
        cols[i % 2].image(str(f), caption=f.stem)

with tab_about:
    st.markdown(
        "**Pipeline:** synthetic cohort (seed 42) → integrity and plausibility checks → one-hot encoding "
        "and standard scaling → five class-weighted classifiers under stratified 5-fold CV → selection on "
        "recall → SHAP explanation → progressive ablation.\n\n"
        "**Inputs:** 24 non-invasive attributes. BMI and waist-hip ratio are computed from the measurements.\n\n"
        "**Limits:** trained on synthetic data; results must be re-established on real NFHS-5 microdata "
        "before any clinical use. Nothing you enter is stored.")
