"""Functional requirement tests. Test IDs match docs/FR_NFR_test_cases.md."""
import numpy as np
import pandas as pd
import pytest

import config as C
import predict as P


# FR1: questionnaire -> 24 attributes, BMI and waist-hip ratio derived
def test_TC_FR1_01_record_has_24_attributes(typical):
    raw = P.build_record(**typical)
    assert list(raw.columns) == C.RAW_FEATURES and raw.shape == (1, 24)


def test_TC_FR1_02_bmi_and_whr_derived(typical):
    raw = P.build_record(**typical)
    assert raw["bmi"].iloc[0] == pytest.approx(58 / 1.55 ** 2, abs=0.01)
    assert raw["waist_hip_ratio"].iloc[0] == pytest.approx(82 / 94, abs=0.001)


# FR2: input validation (boundary and negative cases)
@pytest.mark.parametrize("age", [18, 79])
def test_TC_FR2_01_age_boundaries_accepted(typical, age):
    P.build_record(**{**typical, "age": age})


@pytest.mark.parametrize("age", [17, 80, -5])
def test_TC_FR2_02_age_out_of_range_rejected(typical, age):
    with pytest.raises(ValueError, match="Age"):
        P.build_record(**{**typical, "age": age})


def test_TC_FR2_03_implausible_bmi_rejected(typical):
    with pytest.raises(ValueError, match="BMI"):
        P.build_record(**{**typical, "weight_kg": 150, "height_cm": 150})   # BMI 66.7


@pytest.mark.parametrize("field,value", [("sex", "Other"), ("education", "PhD"), ("physical_activity", "Extreme")])
def test_TC_FR2_04_invalid_category_rejected(typical, field, value):
    with pytest.raises(ValueError):
        P.build_record(**{**typical, field: value})


@pytest.mark.parametrize("value", ["abc", None, float("nan")])
def test_TC_FR2_05_non_numeric_rejected(typical, value):
    with pytest.raises(ValueError):
        P.build_record(**{**typical, "height_cm": value})


@pytest.mark.parametrize("waist,hip", [(140, 60), (50, 150)])
def test_TC_FR2_06_impossible_waist_hip_ratio_rejected(typical, waist, hip):
    with pytest.raises(ValueError, match="Waist-hip ratio"):
        P.build_record(**{**typical, "waist_cm": waist, "hip_cm": hip})


# FR3: risk score and screening flag
def test_TC_FR3_01_score_in_unit_interval_and_flag_consistent(bundle, typical):
    out = P.predict(bundle, P.build_record(**typical))
    assert 0.0 <= out["risk"] <= 1.0
    assert out["positive"] == (out["risk"] >= out["threshold"])


def test_TC_FR3_02_high_risk_profile_scores_higher(bundle, typical):
    low = P.build_record(**{**typical, "age": 25, "physical_activity": "High"})
    high = P.build_record(**{**typical, "age": 65, "weight_kg": 80, "waist_cm": 100, "hip_cm": 102,
                             "physical_activity": "Low", "family_history_diabetes": True, "hypertension": True})
    assert P.predict(bundle, high)["risk"] > P.predict(bundle, low)["risk"]
    assert P.predict(bundle, high)["positive"]


def test_TC_FR3_03_matches_paper_holdout(bundle):
    """Saved LR model reproduces Table IV of the paper exactly."""
    lr = bundle["holdout"]["Logistic Regression"]
    assert (lr["TN"], lr["FP"], lr["FN"], lr["TP"]) == (11413, 6283, 934, 1370)


# FR4: per-person SHAP explanation
def test_TC_FR4_01_explanation_covers_all_attributes(bundle, typical):
    base, df = P.explain(bundle, P.build_record(**typical))
    assert len(df) == 24 and set(df["attribute"]) == set(C.RAW_FEATURES)
    assert df["shap"].abs().is_monotonic_decreasing


def test_TC_FR4_02_shap_additivity(bundle, typical):
    """The explanation adds up to the score shown to the user (same Logistic Regression model)."""
    raw = P.build_record(**typical)
    base, df = P.explain(bundle, raw)
    log_odds = bundle["selected"].decision_function(P.encode(raw)[bundle["features"]])[0]
    assert base + df["shap"].sum() == pytest.approx(log_odds, abs=1e-6)


# FR5: synthetic data generation and validation
@pytest.fixture(scope="module")
def data():
    from generate_data import generate
    return generate()


def test_TC_FR5_01_cohort_size_and_integrity(data):
    assert data.shape == (100_000, 25)
    assert data.isna().sum().sum() == 0 and data.duplicated().sum() == 0


def test_TC_FR5_02_prevalence_calibrated(data):
    assert 100 * data[C.TARGET].mean() == pytest.approx(11.52, abs=0.01)


def test_TC_FR5_03_values_within_bounds(data):
    for col, (lo, hi) in P.LIMITS.items():
        assert data[col].between(lo, hi).all(), col


# FR6: five-model comparison and recall-based selection
def test_TC_FR6_01_five_models_compared():
    t3 = pd.read_csv(C.RESULTS_DIR / "table3_cv_results.csv")
    assert set(t3["Model"]) == {"Logistic Regression", "Decision Tree", "SVM (Linear)", "Random Forest", "XGBoost"}


def test_TC_FR6_02_selected_model_has_highest_recall():
    t3 = pd.read_csv(C.RESULTS_DIR / "table3_cv_results.csv")
    assert t3.loc[t3["Recall"].idxmax(), "Model"] == "Logistic Regression"


# FR7: progressive ablation A-D
def test_TC_FR7_01_ablation_four_configurations():
    t5 = pd.read_csv(C.RESULTS_DIR / "table5_ablation_xgboost.csv")
    assert t5["Configuration"].str[0].tolist() == ["A", "B", "C", "D"]
    assert t5["Features"].tolist() == [27, 26, 25, 22]


# FR8: web interface end to end
def test_TC_FR8_01_app_end_to_end():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(C.ROOT / "app" / "app.py"), default_timeout=120).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    assert any(m.label == "Risk score" for m in at.metric)
    assert at.success or at.error
