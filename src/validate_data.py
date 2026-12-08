"""Audit the generated file for integrity and epidemiological plausibility (Tables I and II)."""
import numpy as np
import pandas as pd

import config as C
from generate_data import generate


def main():
    df = pd.read_csv(C.DATA_FILE)

    # Round-trip check: the reloaded file must equal the freshly generated frame
    fresh = generate()
    pd.testing.assert_frame_equal(df, fresh, check_dtype=False)
    for col in ("sex", "residence", "education"):
        assert df[col].notna().all(), f"label reinterpreted as missing in {col}"

    bmi_check = df["weight_kg"] / (df["height_cm"] / 100) ** 2
    checks = {
        "records": len(df),
        "input_attributes": len(C.RAW_FEATURES),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_records": int(df.duplicated().sum()),
        "constant_columns": int((df.nunique() <= 1).sum()),
        "max_abs_bmi_inconsistency": round(float(np.abs(bmi_check - df["bmi"]).max()), 3),
        "age_min": int(df["age"].min()),
        "age_max": int(df["age"].max()),
    }
    # no artificial spike at the bounds: share of records sitting exactly on min or max of continuous variables
    for col in ("height_cm", "bmi", "waist_cm", "hip_cm", "sleep_hours"):
        checks[f"share_at_bounds_{col}"] = round(float(((df[col] == df[col].min()) | (df[col] == df[col].max())).mean()), 5)
    pd.Series(checks, name="value").to_csv(C.RESULTS_DIR / "data_audit.csv", header=True)

    plaus = pd.DataFrame([
        ["Diabetes prevalence (%)", 100 * df[C.TARGET].mean(), 11.4],
        ["Hypertension prevalence (%)", 100 * df["hypertension"].mean(), 35.5],
        ["Family history of diabetes (%)", 100 * df["family_history_diabetes"].mean(), 21.0],
        ["Mean body mass index (kg/m2)", df["bmi"].mean(), 23.0],
        ["Urban residence (%)", 100 * (df["residence"] == "Urban").mean(), 35.0],
    ], columns=["Indicator", "Dataset", "Published"]).round(2)
    plaus.to_csv(C.RESULTS_DIR / "table2_plausibility.csv", index=False)

    print(pd.Series(checks).to_string())
    print()
    print(plaus.to_string(index=False))


if __name__ == "__main__":
    main()
