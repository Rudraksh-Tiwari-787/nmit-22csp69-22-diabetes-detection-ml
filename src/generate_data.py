"""Generate the synthetic cohort on the NFHS-5 variable schema.

The data are SYNTHETIC. Marginal distributions are calibrated to published Indian
figures and the outcome comes from a latent logistic model with deliberate
nonlinearity, interaction, unobserved frailty and label noise, so that the
classification task is realistically difficult rather than trivially separable.

Bounded variables are drawn by rejection sampling (never clipped), so no variable
piles up at its minimum or maximum. A fixed seed makes the file reproducible.
"""
import numpy as np
import pandas as pd

import config as C


def bounded(sampler, lo, hi, n, rng):
    """Rejection sampling: redraw every value that falls outside [lo, hi]."""
    x = sampler(rng, n)
    bad = (x < lo) | (x > hi)
    while bad.any():
        x[bad] = sampler(rng, int(bad.sum()))
        bad = (x < lo) | (x > hi)
    return x


def bounded_cond(mean, sd, lo, hi, rng):
    """Rejection sampling for a normal variable whose mean differs per record."""
    x = rng.normal(mean, sd)
    bad = (x < lo) | (x > hi)
    while bad.any():
        x[bad] = rng.normal(mean[bad], sd)
        bad = (x < lo) | (x > hi)
    return x


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def calibrate(linear, target, lo=-15.0, hi=15.0):
    """Find the intercept that makes the mean probability equal to `target` (bisection)."""
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoid(linear + mid).mean() < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def generate(n=C.N_RECORDS, seed=C.SEED):
    rng = np.random.default_rng(seed)

    # ---------------- demographics ----------------
    age = np.round(bounded(lambda r, k: 18 + r.gamma(2.2, 10.5, k), 18, 79, n, rng)).astype(int)
    male = rng.random(n) < 0.49
    urban = rng.random(n) < 0.35
    wealth = rng.choice([1, 2, 3, 4, 5], n, p=[0.2] * 5)
    wealth = np.where(urban, np.minimum(5, wealth + rng.binomial(1, 0.45, n)), wealth)
    edu_score = 0.5 * (wealth - 3) + 0.4 * urban - 0.025 * (age - 40) + rng.normal(0, 1, n)
    education = pd.cut(edu_score, [-np.inf, -0.9, 0.0, 0.9, np.inf],
                       labels=["No education", "Primary", "Secondary", "Higher"]).astype(str)

    # ---------------- anthropometry ----------------
    height = bounded_cond(np.where(male, 164.0, 152.0), 6.5, 135, 195, rng)
    bmi_mean = 22.4 + 0.035 * (np.minimum(age, 55) - 40) + 0.45 * (wealth - 3) + 0.7 * urban
    bmi = bounded_cond(bmi_mean, 4.0, 14.0, 45.0, rng)
    weight = bmi * (height / 100) ** 2
    waist = bounded_cond(np.where(male, 82.0, 79.0) + 2.3 * (bmi - 23) + 0.08 * (age - 40), 5.5, 50, 140, rng)
    hip = bounded_cond(np.where(male, 91.0, 94.0) + 2.0 * (bmi - 23), 5.0, 60, 150, rng)
    whr = waist / hip

    # ---------------- lifestyle ----------------
    activity = rng.choice([0, 1, 2], n, p=[0.30, 0.45, 0.25])            # 0 low, 1 moderate, 2 high
    activity = np.where(urban & (rng.random(n) < 0.25), np.maximum(activity - 1, 0), activity)
    smokes = rng.random(n) < np.where(male, 0.23, 0.02)
    smokeless = rng.random(n) < np.where(male, 0.27, 0.08)
    alcohol = rng.random(n) < np.where(male, 0.19, 0.013)
    sleep = np.round(bounded(lambda r, k: r.normal(7.0, 1.2, k), 3, 12, n, rng), 1)

    # ---------------- diet: 0 never, 1 occasionally, 2 weekly, 3 daily ----------------
    def freq(p_base, shift=None):
        f = rng.choice([0, 1, 2, 3], n, p=p_base)
        if shift is not None:
            f = np.where(shift & (rng.random(n) < 0.3), np.minimum(f + 1, 3), f)
        return f

    fried = freq([0.10, 0.42, 0.38, 0.10], urban)
    aerated = freq([0.25, 0.50, 0.20, 0.05], urban)
    vegetables = freq([0.01, 0.07, 0.32, 0.60])
    fruits = freq([0.05, 0.40, 0.40, 0.15], wealth >= 4)
    pulses = freq([0.01, 0.07, 0.42, 0.50])
    milk = freq([0.08, 0.20, 0.25, 0.47], wealth >= 4)

    # ---------------- history ----------------
    family = rng.random(n) < sigmoid(-1.52 + 0.18 * (wealth - 3) + 0.25 * urban)
    htn_lin = 0.055 * (age - 40) + 0.09 * (bmi - 23) + 0.15 * male + 0.15 * smokes + 0.2 * alcohol
    hypertension = rng.random(n) < sigmoid(htn_lin + calibrate(htn_lin, 0.355))   # ICMR-INDIAB-17: 35.5 %

    # ---------------- latent diabetes risk ----------------
    central_obesity = np.where(male, waist > 90, waist > 80)   # Asian-specific cut-offs
    lin = (
        0.030 * (age - 40) + 0.030 * np.maximum(age - 40, 0)   # age effect accelerates beyond 40
        + 0.060 * (bmi - 23)
        + 0.35 * central_obesity                               # threshold effect
        + 0.70 * family
        + 0.045 * (bmi - 23) * family                          # BMI x family-history interaction
        + 0.45 * hypertension
        - 0.18 * (activity - 1)
        + 0.10 * (fried - 1.5) + 0.10 * (aerated - 1.0)
        - 0.06 * (vegetables - 2.5) - 0.05 * (fruits - 1.6) - 0.03 * (pulses - 2.4)
        + 0.12 * smokes + 0.08 * smokeless + 0.10 * alcohol
        + 0.10 * np.abs(sleep - 7.0)
        + 0.15 * urban + 0.05 * (wealth - 3) + 0.05 * male
        + rng.normal(0, 1.0, n)                                # unobserved frailty
    )
    # symmetric label noise e moves prevalence p to p(1-e)+(1-p)e, so solve for the pre-noise target
    pre_noise = (C.TARGET_PREVALENCE - C.LABEL_NOISE) / (1 - 2 * C.LABEL_NOISE)
    y = rng.random(n) < sigmoid(lin + calibrate(lin, pre_noise))
    flip = rng.random(n) < C.LABEL_NOISE
    y = np.where(flip, ~y, y)

    return pd.DataFrame({
        "age": age,
        "sex": np.where(male, "Male", "Female"),
        "residence": np.where(urban, "Urban", "Rural"),
        "education": education,
        "wealth_index": wealth,
        "height_cm": np.round(height, 1),
        "weight_kg": np.round(weight, 1),
        "bmi": np.round(bmi, 2),
        "waist_cm": np.round(waist, 1),
        "hip_cm": np.round(hip, 1),
        "waist_hip_ratio": np.round(whr, 3),
        "physical_activity": activity,
        "smokes_tobacco": smokes.astype(int),
        "smokeless_tobacco": smokeless.astype(int),
        "alcohol": alcohol.astype(int),
        "sleep_hours": sleep,
        "fried_food_freq": fried,
        "aerated_drinks_freq": aerated,
        "vegetables_freq": vegetables,
        "fruits_freq": fruits,
        "pulses_freq": pulses,
        "milk_curd_freq": milk,
        "family_history_diabetes": family.astype(int),
        "hypertension": hypertension.astype(int),
        C.TARGET: y.astype(int),
    })


if __name__ == "__main__":
    df = generate()
    df.to_csv(C.DATA_FILE, index=False)
    print(f"Wrote {len(df):,} records x {df.shape[1]} columns -> {C.DATA_FILE}")
    print(f"Diabetes prevalence: {100 * df[C.TARGET].mean():.2f}%")
