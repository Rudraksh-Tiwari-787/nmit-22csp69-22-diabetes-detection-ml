# Functional and Non-Functional Requirements, Test Cases and Results

Project: Early Diabetes Prediction Using Machine Learning on Non-Invasive Questionnaire Attributes
Course: Major Project Phase-2 (22CSP78), Dept. of CSE, NMIT

Automated tests live in `tests/` and run with `python -m pytest -v`. Every test function is named after its
test case ID below (for example `test_TC_FR2_02_...`).

**Test run recorded here:** 8 Dec 2026 (after the app redesign), Linux, Python 3.13, scikit-learn 1.9.1,
XGBoost 3.4.1, Streamlit 1.68, using the model files saved on the team laptop (Windows, Python 3.12).
Result: **37 executions of 29 automated test cases, 37 passed, 0 failed.** Re-run on your own laptop and on the
deployed app before the review and update the "Status" column if anything differs.

## 1. Functional Requirements

| Req ID | Functional Requirement (SMART) | Expected Outcome | Test Case IDs |
|---|---|---|---|
| FR1 | The system shall accept one questionnaire response of 24 non-invasive attributes (demographic, anthropometric, lifestyle, diet, history) and derive BMI and waist-hip ratio from height, weight, waist and hip, with no laboratory input. | One record with exactly the 24 model attributes in training order; BMI and WHR computed, never typed in. | TC-FR1-01, TC-FR1-02 |
| FR2 | The system shall reject any input outside the range the models were trained on (age 18-79, height 135-195 cm, BMI 14-45, waist 50-140 cm, hip 60-150 cm, waist-hip ratio 0.5-1.4, sleep 3-12 h), any unknown category, and any non-numeric value, with a readable message. | Boundary values accepted; out-of-range, unknown or non-numeric values rejected with a message naming the field. | TC-FR2-01 to TC-FR2-06 |
| FR3 | The system shall return a risk score between 0 and 1 from the selected Logistic Regression model and a screen-positive flag at threshold 0.5. | Score in [0, 1]; flag = score >= 0.5; higher-risk profiles score higher; saved model reproduces the paper's hold-out confusion matrix. | TC-FR3-01 to TC-FR3-03 |
| FR4 | The system shall explain each risk score with per-attribute SHAP contributions of the same Logistic Regression model for all 24 attributes, ranked by magnitude. | 24 contributions, sorted by absolute value, that add up exactly to the model's log-odds for that person (SHAP additivity). | TC-FR4-01, TC-FR4-02 |
| FR5 | The system shall generate a reproducible 100,000-record synthetic cohort on the NFHS-5 schema with prevalence calibrated to 11.4 % (ICMR-INDIAB) and validate its integrity. | 100,000 x 25 table, 0 missing, 0 duplicates, prevalence 11.52 %, every bounded variable within range. | TC-FR5-01 to TC-FR5-03 |
| FR6 | The system shall compare five classifiers (LR, DT, Linear SVM, RF, XGBoost) under stratified 5-fold cross-validation and select the screening model on recall. | Table III contains all five models; Logistic Regression has the highest recall and is selected. | TC-FR6-01, TC-FR6-02 |
| FR7 | The system shall quantify the cost of removing clinically derived attributes through progressive ablation A to D. | Four configurations with 27, 26, 25 and 22 encoded features. | TC-FR7-01 |
| FR8 | A user shall be able to fill in the questionnaire in a web browser and receive the risk score, the screening result and the explanation in one step. | Web app loads without error; pressing "See my result" shows the risk score, a "Get a blood sugar test" or "No test needed right now" result, and the "What drove your score" chart. | TC-FR8-01, TC-DEP-01 |

## 2. Non-Functional Requirements

| Req ID | NFR Category | NFR Description (SMART) | Acceptance Criteria | Test Case IDs |
|---|---|---|---|---|
| NFR1 | Performance (latency) | Prediction plus SHAP explanation for one person shall complete quickly on a standard CPU. | 95th percentile < 2 s over 50 runs. | TC-NFR1-01, TC-DEP-02 |
| NFR2 | Performance (start-up) | The app shall be ready quickly after start, including on a cloud host with different library versions. | Saved models load in < 5 s; if they cannot be used, retraining from the seeded generator finishes in < 60 s and gives identical results. | TC-NFR2-01, TC-NFR2-02 |
| NFR3 | Accuracy (AI/ML) | The selected model shall detect most diabetic cases on unseen data. | Hold-out recall >= 0.55 and ROC-AUC >= 0.65 on the 20 % hold-out (20,000 records). | TC-NFR3-01 |
| NFR4 | Reliability | Invalid input shall never crash the application. | The app shows an error message and keeps running. | TC-NFR4-01, TC-DEP-03 |
| NFR5 | Reproducibility | The same seed shall give identical data and identical predictions. | Two runs give byte-identical data and the same risk score. | TC-NFR5-01 |
| NFR6 | Resource utilisation | The app shall fit within a free cloud tier. | Process memory < 1 GB after 20 predictions. | TC-NFR6-01 |
| NFR7 | Security / privacy | The app shall not store any answers a user enters. | No file in the project changes during a prediction. | TC-NFR7-01 |
| NFR8 | Maintainability | Code shall be modular and documented. | Every module in `src/` and `app/` has a docstring; one shared inference module (`src/predict.py`) used by app and tests. | TC-NFR8-01 |
| NFR9 | Portability / availability | The app shall run on Windows and Linux and be reachable from any browser through a public URL. | Runs locally on Windows and on Streamlit Community Cloud (Linux). | TC-DEP-01, TC-DEP-04 |

## 3. Test Cases and Results

| Test Case ID | Req | Type | Description | Expected | Actual (8 Dec 2026) | Status |
|---|---|---|---|---|---|---|
| TC-FR1-01 | FR1 | Functional | Build a record from a typical response | 24 columns in training order | 1 x 24, correct order | Pass |
| TC-FR1-02 | FR1 | Functional | BMI and WHR derived from measurements | BMI = 58 / 1.55² = 24.14, WHR = 82/94 = 0.872 | Matches to 0.01 / 0.001 | Pass |
| TC-FR2-01 | FR2 | Boundary | Age 18 and age 79 | Accepted | Accepted (2 runs) | Pass |
| TC-FR2-02 | FR2 | Negative / boundary | Age 17, 80, -5 | Rejected, message names Age | Rejected (3 runs) | Pass |
| TC-FR2-03 | FR2 | Negative | 150 kg at 150 cm (BMI 66.7) | Rejected, message names BMI | Rejected | Pass |
| TC-FR2-04 | FR2 | Negative | Sex "Other", education "PhD", activity "Extreme" | Rejected | Rejected (3 runs) | Pass |
| TC-FR2-05 | FR2 | Negative | Height "abc", empty, NaN | Rejected | Rejected (3 runs) | Pass |
| TC-FR2-06 | FR2 | Negative | Waist 140 / hip 60 (ratio 2.33) and waist 50 / hip 150 (ratio 0.33) | Rejected, message names waist-hip ratio | Rejected (2 runs) | Pass |
| TC-FR3-01 | FR3 | Functional | Score range and flag rule | 0 <= score <= 1; flag = score >= 0.5 | Holds | Pass |
| TC-FR3-02 | FR3 | Functional | Age 65, BMI 33, family history, high BP, low activity vs age 25, high activity | High-risk scores higher and is screen-positive | Holds | Pass |
| TC-FR3-03 | FR3 | Functional | Saved LR model on 20 % hold-out | TN 11413, FP 6283, FN 934, TP 1370 (paper Table IV) | Identical | Pass |
| TC-FR4-01 | FR4 | Functional | SHAP explanation coverage | 24 attributes, sorted by abs. value | 24, sorted | Pass |
| TC-FR4-02 | FR4 | Functional | SHAP additivity | base + sum(SHAP) = Logistic Regression log-odds | Equal within 0.000001 | Pass |
| TC-FR5-01 | FR5 | Functional | Cohort size and integrity | 100,000 x 25, 0 missing, 0 duplicates | As expected | Pass |
| TC-FR5-02 | FR5 | Functional | Diabetes prevalence | 11.52 % | 11.52 % | Pass |
| TC-FR5-03 | FR5 | Boundary | All bounded variables in range | 100 % within limits | 100 % | Pass |
| TC-FR6-01 | FR6 | Functional | Table III model list | 5 named models | 5 models | Pass |
| TC-FR6-02 | FR6 | Functional | Highest CV recall | Logistic Regression | LR, recall 0.5913 | Pass |
| TC-FR7-01 | FR7 | Functional | Ablation configurations | A-D with 27/26/25/22 features | As expected | Pass |
| TC-FR8-01 | FR8 | Functional (UI) | Load app, press "See my result" (headless Streamlit test) | No exception; risk score and result shown | Shown: default profile 49 %, "No test needed right now" | Pass |
| TC-NFR1-01 | NFR1 | Performance | 50 x (predict + explain) | p95 < 2 s | Median 8.7 ms, p95 9.7 ms | Pass |
| TC-NFR2-01 | NFR2 | Performance | Load saved models | < 5 s | 10 ms | Pass |
| TC-NFR2-02 | NFR2 | Reliability | No usable model files: retrain fallback | < 60 s, same confusion matrix as paper | 1.4 s, identical | Pass |
| TC-NFR3-01 | NFR3 | Accuracy | Hold-out recall and ROC-AUC (LR) | Recall >= 0.55, AUC >= 0.65 | Recall 0.5946, AUC 0.6617 | Pass |
| TC-NFR4-01 | NFR4 | Negative (UI) | Enter height 150 cm, weight 150 kg (BMI 66.7) in the app and press "See my result" | Error message, no crash | "Please check your answers. BMI must be between 14 and 45 (got 66.7)." shown | Pass |
| TC-NFR5-01 | NFR5 | Reproducibility | Generate twice; load models twice | Identical data and score | Identical | Pass |
| TC-NFR6-01 | NFR6 | Resource | Memory after 20 predictions | < 1 GB | 407 MB | Pass |
| TC-NFR7-01 | NFR7 | Security / privacy | File snapshot before/after prediction | No file changes | None | Pass |
| TC-NFR8-01 | NFR8 | Maintainability | Docstring in every module | All documented | All documented | Pass |
| TC-DEP-01 | FR8, NFR9 | Deployment (manual) | Open the public Streamlit Cloud URL (not a laptop or local-network address) on a phone and a laptop, press "See my result" with the default answers | Risk score 49 % and "No test needed right now" shown | Not yet run | Pending (after deploy) |
| TC-DEP-02 | NFR1 | Performance (manual) | On the deployed app, time 5 submissions | Each result in < 2 s | Not yet run | Pending (after deploy) |
| TC-DEP-03 | NFR4 | Negative (manual) | On the deployed app, enter weight 150 kg and height 150 cm, press "See my result" | "Please check your answers. BMI must be ..." shown, app keeps running | Not yet run | Pending (after deploy) |
| TC-DEP-04 | NFR9 | Portability (manual) | Run `python -m pytest` and `streamlit run app/app.py` on a Windows laptop | 37 passed; app opens | Not yet run | Pending |

## 4. Summary of Test Results

| Total test cases | Executed | Passed | Failed | Pending |
|---|---|---|---|---|
| 33 (29 automated + 4 manual) | 29 (37 runs incl. parameter cases) | 29 | 0 | 4 deployment / portability checks |

Notes
- The risk score and its per-person explanation both come from the selected Logistic Regression model.
  The XGBoost model in `models/` is kept for the paper's global SHAP ranking (Fig. 5). With the model files
  saved on the team laptop, both models reproduce the paper's hold-out confusion matrices exactly.
- The app running on a laptop or a local-network address (e.g. 10.x.x.x:8501) does not count as the
  deployed environment for TC-DEP-01 to TC-DEP-03; use the public Streamlit Community Cloud URL.
- Stress testing (24 h sustained load) and hardware validation from the college template do not apply to a
  single-user screening demo on a managed cloud host, and were not run.
