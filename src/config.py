"""Shared settings for the whole project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
DATA_FILE = DATA_DIR / "nfhs5_schema_synthetic.csv"

SEED = 42
N_RECORDS = 100_000
N_FOLDS = 5
TEST_SIZE = 0.20
TARGET = "diabetes"
TARGET_PREVALENCE = 0.1146   # calibrated to ICMR-INDIAB (11.4 %)
LABEL_NOISE = 0.04           # symmetric label noise

# The 24 raw, non-invasive input attributes, by group
DEMOGRAPHIC = ["age", "sex", "residence", "education", "wealth_index"]
ANTHROPOMETRIC = ["height_cm", "weight_kg", "bmi", "waist_cm", "hip_cm", "waist_hip_ratio"]
LIFESTYLE = ["physical_activity", "smokes_tobacco", "smokeless_tobacco", "alcohol", "sleep_hours"]
DIET = ["fried_food_freq", "aerated_drinks_freq", "vegetables_freq", "fruits_freq", "pulses_freq", "milk_curd_freq"]
HISTORY = ["family_history_diabetes", "hypertension"]
RAW_FEATURES = DEMOGRAPHIC + ANTHROPOMETRIC + LIFESTYLE + DIET + HISTORY
assert len(RAW_FEATURES) == 24

CATEGORICAL = ["education"]  # 4 levels -> 4 one-hot columns, so 24 raw attributes -> 27 encoded features

# Progressive ablation: attributes withdrawn in each configuration
ABLATION = {
    "A: Full attribute set": [],
    "B: No clinical diagnosis": ["hypertension"],
    "C: No clinical history": ["hypertension", "family_history_diabetes"],
    "D: Self-report only": ["hypertension", "family_history_diabetes", "waist_cm", "hip_cm", "waist_hip_ratio"],
}

for _d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(exist_ok=True)
