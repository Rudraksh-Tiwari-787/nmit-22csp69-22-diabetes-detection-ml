# Early Diabetes Prediction on Non-Invasive Questionnaire Attributes

Final-year project: a comparative machine learning study of five classifiers for diabetes
risk screening that uses **no blood test or laboratory input**, evaluated on a synthetic
cohort of 100,000 records built on the NFHS-5 variable schema.

> The dataset is **synthetic**. It is not real NFHS-5 microdata.

## Run it

```bash
pip install -r requirements.txt
```

```bash
python run_all.py
```

```bash
python paper/build_paper.py
```

Demo app (web questionnaire, risk score, per-person SHAP explanation):

```bash
streamlit run app/app.py
```

Tests (functional and non-functional, see `docs/FR_NFR_test_cases.md`):

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

`run_all.py` takes about four minutes and regenerates everything from the fixed seed (42).
`build_paper.py` then writes `paper/IEEE_paper_v8.docx` on the official IEEE A4 conference
template; every number in the paper is read from `results/`, so the paper cannot drift from
the code. `python paper/export_pdf.py pdf paper/IEEE_paper_v8.docx paper/IEEE_paper_v8.pdf`
makes the PDF (needs Microsoft Word).

## Layout

| Path | What it does |
|---|---|
| `src/config.py` | Seed, paths, the 24 attributes, ablation configurations |
| `src/generate_data.py` | Synthetic cohort: latent logistic risk with nonlinearity, interaction, frailty and 4% label noise; rejection sampling for bounded variables |
| `src/validate_data.py` | Integrity audit and epidemiological plausibility (Tables I, II) |
| `src/models.py` | One-hot encoding + standardisation; the five class-weighted classifiers |
| `src/train_evaluate.py` | Stratified 5-fold cross-validation (Table III); 80:20 hold-out confusion matrices and ROC data (Table IV) |
| `src/ablation.py` | Progressive feature ablation with XGBoost (Table V); Logistic Regression as a supplementary run |
| `src/explain_shap.py` | SHAP global ranking and one per-instance explanation |
| `src/make_figures.py` | Figures 1 to 5 at 600 dpi |
| `src/export_models.py` | Trains the selected Logistic Regression and the XGBoost pipeline on the 80 % split and saves them to `models/` |
| `src/predict.py` | Inference layer: input validation, risk score, SHAP explanation (used by the app and the tests) |
| `app/app.py` | Streamlit web app |
| `.streamlit/config.toml` | App theme (colours, fonts) |
| `models/` | Saved pipelines (`*.joblib`) and `model_info.json` |
| `tests/` | pytest suites for the FR and NFR test cases |
| `docs/` | FR / NFR tables, test cases and results |
| `data/` | Generated CSV |
| `results/` | Every table as CSV, ROC curves, SHAP values |
| `figures/` | Publication figures |
| `paper/` | IEEE template, paper builder, the paper itself |

## Headline results (stratified 5-fold cross-validation)

| Model | Accuracy | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.6457 | **0.5913** | 0.2778 | **0.6640** |
| Decision Tree | 0.6660 | 0.5306 | 0.2680 | 0.6442 |
| SVM (Linear) | 0.6491 | 0.5869 | 0.2782 | **0.6640** |
| Random Forest | **0.7557** | 0.4344 | 0.2906 | 0.6600 |
| XGBoost | 0.7095 | 0.4994 | 0.2837 | 0.6562 |

Logistic Regression is selected on recall. Removing every clinically derived attribute
(hypertension, family history, waist, hip, waist-hip ratio) lowers XGBoost ROC-AUC by only 0.0124.

## Deployment

The app is deployed on Streamlit Community Cloud from this repository (main file `app/app.py`).
If the cloud installs a different scikit-learn or XGBoost version than the one that saved `models/`,
the app retrains both models from the seeded generator at start-up (about 5 seconds), giving identical results.
