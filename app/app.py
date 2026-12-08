"""Streamlit web app: diabetes risk screening from a questionnaire, with a per-person SHAP explanation.

Run from the project root:   streamlit run app/app.py
"""
import io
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

BRAND = "Diabetes Risk Check"
REPO = "https://github.com/Rudraksh-Tiwari-787/nmit-22csp69-22-diabetes-detection-ml"
INK, MUTED, RAISE, LOWER, RULE, ACCENT = "#1D2125", "#6B6F73", "#B5462F", "#3D6F94", "#DDD9CF", "#1F4E79"

st.set_page_config(page_title=f"{BRAND}: find out if you need a blood sugar test",
                   page_icon=":material/monitor_heart:", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
  header[data-testid="stHeader"], #MainMenu, footer { display: none !important; }
  [data-testid="stHeaderActionElements"] { display: none !important; }
  [data-testid="stSkillsNudge"] { display: none !important; }
  .block-container { max-width: 1840px; padding: 0 clamp(1.25rem, 5vw, 6rem) !important; }
  html { scroll-behavior: smooth; }

  .nav { display: flex; align-items: center; justify-content: space-between; padding: 1.1rem 0;
         border-bottom: 1px solid #DDD9CF; margin-bottom: 3.5rem; }
  .brand { display: flex; align-items: center; gap: .55rem; font-weight: 600; font-size: 1.02rem;
           color: #1D2125 !important; text-decoration: none !important; }
  .brand svg { display: block; }
  .links a { color: #3A3F44 !important; text-decoration: none !important; font-size: .92rem;
             margin-left: 1.8rem; }
  .links a:hover { color: #1F4E79 !important; }
  .links a.cta { color: #fff !important; background: #1F4E79; padding: .5rem .95rem; border-radius: 4px; }
  .links a.cta:hover { background: #173C5E; }

  .hero { display: grid; grid-template-columns: 1.15fr 1fr; gap: clamp(2rem, 5vw, 6rem);
          align-items: center; margin-bottom: 4.5rem; }
  .hero h1 { font-size: clamp(2.4rem, 3.6vw, 3.8rem); line-height: 1.08; letter-spacing: -.01em; max-width: 15ch;
             margin: 0 0 1rem; padding: 0; }
  .hero p { font-size: 1.15rem; line-height: 1.55; color: #3A3F44; max-width: 34rem; margin: 0; }
  .facts { display: flex; gap: 2.4rem; margin: 2.2rem 0 0; padding: 0; list-style: none; }
  .facts li { margin: 0; }
  .facts b { display: block; font-size: 1.5rem; font-weight: 600; color: #1D2125; }
  .facts span { font-size: .85rem; color: #6B6F73; }
  .panel { background: #FFFFFF; border: 1px solid #DDD9CF; border-radius: 6px; padding: 1.6rem 1.8rem;
           box-shadow: 0 1px 2px rgba(29,33,37,.04); }
  .panel h4 { font-family: inherit; font-size: .78rem; letter-spacing: .08em; text-transform: uppercase;
              color: #6B6F73; font-weight: 500; margin: 0 0 .6rem; padding: 0; }
  .row { display: grid; grid-template-columns: 2rem 1fr auto; gap: .2rem .8rem; padding: .85rem 0;
         border-top: 1px solid #ECE9E2; align-items: baseline; }
  .row i { font-style: normal; font-size: .8rem; color: #1F4E79; font-weight: 600; }
  .row b { font-weight: 600; color: #1D2125; }
  .row em { font-style: normal; font-size: .8rem; color: #6B6F73; }
  .row span { grid-column: 2 / 4; font-size: .86rem; color: #6B6F73; }
  .panel .out { margin-top: .6rem; padding-top: 1rem; border-top: 1px solid #DDD9CF; font-size: .9rem;
                color: #3A3F44; }

  .kicker { font-size: .76rem; letter-spacing: .1em; text-transform: uppercase; color: #1F4E79;
            font-weight: 600; margin-bottom: .4rem; }
  .h2 { font-family: Newsreader, serif; font-size: 2rem; font-weight: 500; line-height: 1.2;
        margin: 0 0 .5rem; color: #1D2125; }
  .sub { color: #3A3F44; max-width: 40rem; margin-bottom: 1.6rem; }
  .anchor { position: relative; top: -1.5rem; }
  .gap { height: 5rem; }

  .st-key-screen { background: #FFFFFF; border: 1px solid #DDD9CF; border-radius: 6px;
                   padding: 2rem 2.2rem 1.8rem; box-shadow: 0 1px 2px rgba(29,33,37,.04); }
  .group { font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; color: #6B6F73;
           border-bottom: 1px solid #DDD9CF; padding-bottom: .35rem; margin: .4rem 0 .9rem; }
  .group i { font-style: normal; color: #1F4E79; margin-right: .5rem; }

  .track { position: relative; height: 10px; border-radius: 5px; margin: .6rem 0 .3rem;
           background: linear-gradient(90deg, #DCE6EE 0%, #DCE6EE var(--t), #F2D9D2 var(--t), #F2D9D2 100%); }
  .marker { position: absolute; top: -5px; width: 4px; height: 20px; border-radius: 2px;
            background: #1D2125; transform: translateX(-2px); }
  .tick { position: absolute; top: 14px; font-size: .72rem; color: #6B6F73; transform: translateX(-50%);
          white-space: nowrap; }
  .measure { font-size: .9rem; color: #3A3F44; margin-top: 1.4rem; }
  .measure b { font-weight: 600; color: #1D2125; }
  .note { font-size: .8rem; line-height: 1.45; color: #6B6F73; margin-top: .5rem; }

  .steps { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.6rem; }
  .step { border-top: 2px solid #1F4E79; padding-top: .9rem; }
  .step b { display: block; font-weight: 600; margin-bottom: .35rem; color: #1D2125; }
  .step span { font-size: .92rem; color: #3A3F44; line-height: 1.5; }
  .step small { display: block; font-size: .78rem; color: #6B6F73; margin-bottom: .4rem; }

  .foot { border-top: 1px solid #DDD9CF; margin-top: 5rem; padding: 1.6rem 0 2.4rem; display: flex;
          justify-content: space-between; gap: 2rem; font-size: .82rem; color: #6B6F73; }
  .foot a { color: #3A3F44 !important; }
  @media (max-width: 800px) {
    .links a:not(.cta) { display: none; }
    .hero { grid-template-columns: 1fr; }
    .steps { grid-template-columns: 1fr 1fr; }
    .foot { flex-direction: column; }
  }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models...")
def get_models():
    return P.load_models()


bundle, source = get_models()
lr = bundle["holdout"]["Logistic Regression"]
FREQ_NAME = {v: k for k, v in P.FREQ.items()}
ACTIVITY_NAME = {v: k for k, v in P.ACTIVITY.items()}
LABEL = {**P.PRETTY, "sex": "Sex", "residence": "Residence", "hypertension": "High blood pressure",
         "family_history_diabetes": "Diabetes in family", "aerated_drinks_freq": "Soft drinks"}


def readable(attr, value):
    """Turn a stored attribute value back into what the person actually answered."""
    if attr in P.BINARY_FIELDS:
        return "yes" if value else "no"
    if attr in P.DIET_FIELDS:
        return FREQ_NAME[value].lower()
    if attr == "physical_activity":
        return ACTIVITY_NAME[value].lower()
    if attr == "wealth_index":
        return f"{value} of 5"
    if attr in ("height_cm", "waist_cm", "hip_cm"):
        return f"{value:g} cm"
    if attr == "weight_kg":
        return f"{value:g} kg"
    if attr == "sleep_hours":
        return f"{value:g} h"
    if attr == "bmi":
        return f"{value:.1f}"
    if attr == "waist_hip_ratio":
        return f"{value:.2f}"
    return str(value).lower() if isinstance(value, str) else str(value)


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def group(n, title):
    html(f'<div class="group"><i>{n}</i>{title}</div>')


def heading(anchor, kicker, title, sub=""):
    html(f'<div class="anchor" id="{anchor}"></div><div class="kicker">{kicker}</div>'
         f'<div class="h2">{title}</div>' + (f'<p class="sub">{sub}</p>' if sub else ""))


LOGO = ('<svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true">'
        f'<rect width="22" height="22" rx="5" fill="{ACCENT}"/>'
        '<path d="M4 12h3.2l1.8-4.5 3 8 2-5.5H18" fill="none" stroke="#fff" stroke-width="1.7" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>')

html(f"""
<nav class="nav">
  <a class="brand" href="#top">{LOGO}{BRAND}</a>
  <div class="links">
    <a href="#how">How it works</a><a href="#accuracy">Accuracy</a>
    <a href="{REPO}" target="_blank" rel="noopener">Source</a>
    <a class="cta" href="#check">Check your risk</a>
  </div>
</nav>
<div class="anchor" id="top"></div>
<section class="hero"><div>
  <h1>Should you get tested for diabetes?</h1>
  <p>Answer a short questionnaire about your body, your habits and your family. We tell you whether
     a blood sugar test is worth it, and what pushed your result up or down.</p>
  <ul class="facts">
    <li><b>2 min</b><span>to complete</span></li>
    <li><b>No needles</b><span>no blood sample or lab report</span></li>
    <li><b>Private</b><span>nothing you enter is saved</span></li>
  </ul></div>
  <aside class="panel">
    <h4>What we ask about</h4>
    <div class="row"><i>01</i><b>About you</b><em>5 questions</em>
      <span>Age, sex, education, where you live, household wealth</span></div>
    <div class="row"><i>02</i><b>Body measurements</b><em>4 questions</em>
      <span>Height, weight, waist and hip, taken with a tape</span></div>
    <div class="row"><i>03</i><b>Habits and history</b><em>7 questions</em>
      <span>Exercise, sleep, tobacco, alcohol, blood pressure, family history</span></div>
    <div class="row"><i>04</i><b>Diet</b><em>6 questions</em>
      <span>How often you eat fried food, fruit, vegetables, pulses, dairy, soft drinks</span></div>
    <div class="out">You get a risk score, a clear answer on whether to get tested, and the answers
      that mattered most.</div>
  </aside>
</section>
""")

heading("check", "Screening", "Your answers")

with st.container(key="screen"):
    with st.form("questionnaire", border=False):
        left, right = st.columns(2, gap="large")
        with left:
            group("01", "About you")
            a1, a2 = st.columns(2)
            age = a1.number_input("Age (years)", 18, 79, 45, 1)
            education = a2.selectbox("Education", P.EDUCATION, index=2)
            sex = a1.radio("Sex", ["Male", "Female"], horizontal=True)
            residence = a2.radio("Residence", ["Urban", "Rural"], horizontal=True)
            wealth = st.select_slider("Household wealth (1 = poorest fifth, 5 = richest fifth)",
                                      [1, 2, 3, 4, 5], 3)
            group("02", "Body measurements")
            m1, m2 = st.columns(2)
            height = m1.number_input("Height (cm)", 135.0, 195.0, 162.0, 0.5, format="%.1f")
            weight = m2.number_input("Weight (kg)", 25.0, 170.0, 65.0, 0.5, format="%.1f")
            waist = m1.number_input("Waist (cm)", 50.0, 140.0, 85.0, 0.5, format="%.1f")
            hip = m2.number_input("Hip (cm)", 60.0, 150.0, 95.0, 0.5, format="%.1f")
        with right:
            group("03", "Habits and history")
            h1, h2 = st.columns(2)
            activity = h1.selectbox("Physical activity", list(P.ACTIVITY), index=1)
            sleep = h2.number_input("Sleep (hours a night)", 3.0, 12.0, 7.0, 0.5, format="%.1f")
            smokes = h1.checkbox("Smokes tobacco")
            smokeless = h1.checkbox("Chews tobacco / gutkha")
            alcohol = h1.checkbox("Drinks alcohol")
            family = h2.checkbox("Diabetes in the family")
            htn = h2.checkbox("Told by a doctor you have high blood pressure")
            group("04", "How often do you eat or drink")
            defaults = {"fried_food_freq": "Weekly", "aerated_drinks_freq": "Occasionally",
                        "vegetables_freq": "Daily", "fruits_freq": "Weekly", "pulses_freq": "Daily",
                        "milk_curd_freq": "Daily"}
            d1, d2 = st.columns(2)
            diet = {}
            for i, (k, v) in enumerate(defaults.items()):
                diet[k] = (d1 if i % 2 == 0 else d2).selectbox(LABEL[k], list(P.FREQ),
                                                               index=list(P.FREQ).index(v), key=k)
        submitted = st.form_submit_button("See my result", type="primary")

    if submitted:
        try:
            raw = P.build_record(age, sex, residence, education, wealth, height, weight, waist, hip, activity,
                                 sleep, diet, smokes, smokeless, alcohol, family, htn)
        except ValueError as e:
            st.error(f"Please check your answers. {e}")
            st.stop()
        out = P.predict(bundle, raw)
        base, contrib = P.explain(bundle, raw)
        risk, thr = out["risk"], out["threshold"]

        st.divider()
        a, b = st.columns([2, 3], gap="large")
        with a:
            group("", "Your result")
            st.metric("Risk score", f"{risk:.0%}")
            html(f'<div class="track" style="--t:{thr:.0%}"><div class="marker" style="left:{risk:.1%}"></div>'
                 f'<div class="tick" style="left:0%;transform:none">0</div>'
                 f'<div class="tick" style="left:{thr:.0%}">test recommended above {thr:.0%}</div>'
                 f'<div class="tick" style="left:100%;transform:translateX(-100%)">100</div></div>')
            st.write("")
            if out["positive"]:
                st.error("Get a blood sugar test. Ask for fasting glucose or HbA1c to confirm.",
                         icon=":material/arrow_upward:")
            else:
                st.success("No test needed right now. Check again if your weight or habits change.",
                           icon=":material/check:")
            html(f'<div class="measure">BMI <b>{raw["bmi"].iloc[0]:.1f}</b> &nbsp;&middot;&nbsp; '
                 f'Waist-to-hip ratio <b>{raw["waist_hip_ratio"].iloc[0]:.2f}</b></div>'
                 '<div class="note">The score ranks people by risk. It is not the chance that you have '
                 'diabetes, and it is not a diagnosis.</div>')
        with b:
            group("", "What drove your score")
            top = contrib.head(8).iloc[::-1]
            labels = [f"{LABEL[a]}: {readable(a, v)}" for a, v in zip(top["attribute"], top["value"])]
            plt.rcParams.update({"font.size": 10, "axes.edgecolor": RULE, "text.color": INK,
                                 "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
            fig, ax = plt.subplots(figsize=(7.2, 3.6))
            fig.patch.set_alpha(0)
            ax.set_facecolor("none")
            ax.barh(labels, top["shap"], height=0.62, color=[RAISE if s > 0 else LOWER for s in top["shap"]])
            ax.axvline(0, color=INK, lw=0.8)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.grid(axis="x", color=RULE, lw=0.6)
            ax.set_axisbelow(True)
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            ax.set_xlabel("Effect on risk score (SHAP, log-odds)")
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=200, transparent=True)
            plt.close(fig)
            st.image(buf, width=720)   # fixed size: text stays the same size on wide screens
            html(f'<div class="note"><span style="color:{RAISE}">&#9632;</span> pushes risk up &nbsp; '
                 f'<span style="color:{LOWER}">&#9632;</span> pushes risk down</div>')

html('<div class="gap"></div>')
heading("how", "Method", "How it works",
        "A questionnaire can't replace a blood test. It can tell you who should go and get one.")
html("""
<div class="steps">
  <div class="step"><small>01</small><b>You answer</b><span>22 questions anyone can answer at home
    with a measuring tape. BMI and waist-to-hip ratio are calculated for you.</span></div>
  <div class="step"><small>02</small><b>The model scores you</b><span>A logistic regression model,
    trained on 80,000 synthetic records, turns your answers into a risk score.</span></div>
  <div class="step"><small>03</small><b>We explain it</b><span>SHAP shows which answers raised or
    lowered your score on that same model, so the result is never a black box.</span></div>
  <div class="step"><small>04</small><b>You decide</b><span>Above the line, get a fasting glucose or
    HbA1c test. Below it, no test is needed for now.</span></div>
</div>
""")

html('<div class="gap"></div>')
heading("accuracy", "Evidence", "How accurate is it?",
        "We compared five classifiers and kept the one that misses the fewest people with diabetes. "
        "In screening, a missed case costs more than a false alarm.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Synthetic records", "100,000", help="80,000 used for training, 20,000 held out for testing. Generated on the NFHS-5 survey schema; not real patients.")
m2.metric("Diabetics caught (recall)", f"{lr['recall']:.0%}", help="On the 20,000 held-out records.")
m3.metric("ROC-AUC", f"{lr['roc_auc']:.2f}", help="On the 20,000 held-out records.")
m4.metric("Models compared", "5")


def pm(df, cols):
    """Merge each metric with its SD column into one 'mean ± sd' column."""
    df = df.copy()
    for c in cols:
        if f"{c} SD" in df:
            df[c] = df[c].map("{:.3f}".format) + " ± " + df.pop(f"{c} SD").map("{:.3f}".format)
    return df


with st.expander("Full results: tables and figures"):
    files = {"cv": "table3_cv_results.csv", "hold": "table4_holdout_confusion.csv",
             "abl": "table5_ablation_xgboost.csv"}
    have = {k: C.RESULTS_DIR / f for k, f in files.items() if (C.RESULTS_DIR / f).exists()}
    if "cv" in have:
        st.markdown("**Five classifiers, stratified 5-fold cross-validation**")
        st.dataframe(pm(pd.read_csv(have["cv"]), ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]),
                     hide_index=True)
    if "hold" in have:
        st.markdown("**20% hold-out set**")
        st.dataframe(pd.read_csv(have["hold"]), hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in ("Precision", "Recall", "Accuracy", "ROC-AUC")})
    if "abl" in have:
        st.markdown("**Dropping clinical inputs (XGBoost)**")
        st.caption("Removing hypertension, family history and the waist and hip measurements costs little "
                   "ROC-AUC, so the screen still works on self-reported answers alone.")
        st.dataframe(pm(pd.read_csv(have["abl"]), ["ROC-AUC", "Recall"]), hide_index=True,
                     column_config={"ROC-AUC Loss": st.column_config.NumberColumn(format="%.4f")})
    captions = {"fig1_methodology": "Method, end to end", "fig2_cm_logreg": "Confusion matrix, Logistic Regression",
                "fig3_cm_rf": "Confusion matrix, Random Forest", "fig4_roc": "ROC curves, all five models",
                "fig5_shap_ranking": "Most influential inputs (mean |SHAP|)"}
    figs = sorted(C.FIGURES_DIR.glob("*.png"))
    cols = st.columns(2, gap="large")
    for i, f in enumerate(figs):
        cols[i % 2].image(str(f), caption=captions.get(f.stem, f.stem))

html(f"""
<div class="foot">
  <div><b style="color:#1D2125">{BRAND}</b><br>A screening aid, not a diagnosis. The model was trained on
    synthetic data built on the NFHS-5 survey schema and must be validated on real records before clinical use.</div>
  <div style="white-space:nowrap"><a href="{REPO}" target="_blank" rel="noopener">Source code</a></div>
</div>
""")
