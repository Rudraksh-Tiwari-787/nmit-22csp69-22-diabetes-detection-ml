"""Publication figures at 600 dpi, 8 pt Times New Roman, sized for one IEEE column (no in-figure titles)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

import config as C

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "mathtext.fontset": "stix"})
SAVE = dict(dpi=600, bbox_inches="tight", pad_inches=0.02)

LABELS = {
    "age": "Age", "sex": "Sex", "residence": "Residence", "education": "Education", "wealth_index": "Wealth index",
    "height_cm": "Height", "weight_kg": "Weight", "bmi": "Body mass index", "waist_cm": "Waist circumference",
    "hip_cm": "Hip circumference", "waist_hip_ratio": "Waist–hip ratio", "physical_activity": "Physical activity",
    "smokes_tobacco": "Smoked tobacco", "smokeless_tobacco": "Smokeless tobacco", "alcohol": "Alcohol",
    "sleep_hours": "Sleep duration", "fried_food_freq": "Fried food", "aerated_drinks_freq": "Aerated drinks",
    "vegetables_freq": "Vegetables", "fruits_freq": "Fruits", "pulses_freq": "Pulses", "milk_curd_freq": "Milk and curd",
    "family_history_diabetes": "Family history of diabetes", "hypertension": "Self-reported hypertension",
}


def methodology():
    steps = ["Synthetic dataset\n(100,000 records)", "Validation", "Preprocessing", "Encoding and scaling",
             "Stratified 5-fold\ncross-validation", "Model training\n(5 classifiers)", "Performance evaluation",
             "SHAP explainability", "Progressive ablation", "Model selection\n(recall)"]
    W, H, bw, bh, gap = 3.3, 2.55, 1.42, 0.38, 0.14
    xl, xr = 0.08, W - 0.08 - bw
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    pos = []
    for i, s in enumerate(steps):
        col, row = divmod(i, 5)
        x, y = (xl if col == 0 else xr), H - 0.06 - bh - row * (bh + gap)
        pos.append((x, y))
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc="#EDEDED", ec="black", lw=0.9))
        ax.text(x + 0.06, y + bh - 0.05, str(i + 1), ha="left", va="top", fontsize=7, fontweight="bold")
        ax.text(x + bw / 2 + 0.04, y + bh / 2, s, ha="center", va="center", fontsize=8, linespacing=1.15)
    arrow = dict(arrowstyle="-|>", lw=0.9, color="black", mutation_scale=7, shrinkA=0, shrinkB=0)
    for i in range(9):
        if i != 4:
            x, y = pos[i]
            ax.annotate("", xy=(x + bw / 2, pos[i + 1][1] + bh), xytext=(x + bw / 2, y), arrowprops=arrow)
    (x5, y5), (x6, y6) = pos[4], pos[5]
    xm = (x5 + bw + x6) / 2
    ax.plot([x5 + bw, xm, xm], [y5 + bh / 2, y5 + bh / 2, y6 + bh / 2], color="black", lw=0.9)
    ax.annotate("", xy=(x6, y6 + bh / 2), xytext=(xm, y6 + bh / 2), arrowprops=arrow)
    fig.savefig(C.FIGURES_DIR / "fig1_methodology.png", **SAVE); plt.close(fig)


def confusion(fname, tn, fp, fn, tp):
    total = tn + fp + fn + tp
    vals, names = [[tn, fp], [fn, tp]], [["TN", "FP"], ["FN", "TP"]]
    fig = plt.figure(figsize=(2.75, 2.3))
    ax = fig.add_axes([0.27, 0.2, 0.7, 0.78])
    cmap = plt.get_cmap("Blues")
    for r in range(2):
        for c in range(2):
            v = vals[r][c]
            shade = 0.08 + 0.87 * v / total
            col = "white" if shade > 0.5 else "black"
            ax.add_patch(plt.Rectangle((c, 1 - r), 1, 1, fc=cmap(shade), ec="white", lw=1.2))
            ax.text(c + 0.5, 1 - r + 0.76, names[r][c], ha="center", va="center", color=col)
            ax.text(c + 0.5, 1 - r + 0.49, f"{v:,}", ha="center", va="center", fontsize=11, fontweight="bold", color=col)
            ax.text(c + 0.5, 1 - r + 0.23, f"{100 * v / total:.1f}%", ha="center", va="center", color=col)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(["Non-diabetic", "Diabetic"])
    ax.set_yticks([1.5, 0.5]); ax.set_yticklabels(["Non-diabetic", "Diabetic"], rotation=90, va="center")
    ax.tick_params(length=0); ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class")
    fig.savefig(C.FIGURES_DIR / fname, **SAVE); plt.close(fig)


def roc():
    curves = json.load(open(C.RESULTS_DIR / "roc_curves.json"))
    style = {"Logistic Regression": ("#1B2A6B", "-"), "SVM (Linear)": ("#0E8F8F", "--"),
             "Random Forest": ("#C8502A", "-."), "XGBoost": ("#7B4FA3", ":"), "Decision Tree": ("#E8961E", "-")}
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    for name, c in sorted(curves.items(), key=lambda kv: -kv[1]["auc"]):
        colour, ls = style[name]
        ax.plot(c["fpr"], c["tpr"], color=colour, ls=ls, lw=1.1, label=f"{name} (AUC = {c['auc']:.4f})")
    ax.plot([0, 1], [0, 1], color="grey", ls=(0, (4, 3)), lw=0.8, label="Random baseline (AUC = 0.5000)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.grid(ls=":", lw=0.5, color="0.8"); ax.legend(loc="lower right", fontsize=6.5, frameon=True, handlelength=2.6)
    fig.savefig(C.FIGURES_DIR / "fig4_roc.png", **SAVE); plt.close(fig)


def shap_bar(top=12):
    rank = pd.read_csv(C.RESULTS_DIR / "shap_global_ranking.csv").head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    ax.barh([LABELS.get(a, a) for a in rank["attribute"]], rank["mean_abs_shap"], color="#1B2A6B", height=0.65)
    ax.set_xlabel("Mean absolute SHAP value (log-odds)")
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", length=0)
    fig.savefig(C.FIGURES_DIR / "fig5_shap_ranking.png", **SAVE); plt.close(fig)


def main():
    methodology()
    ho = pd.read_csv(C.RESULTS_DIR / "table4_holdout_confusion.csv").set_index("Model")
    for model, fname in (("Logistic Regression", "fig2_cm_logreg.png"), ("Random Forest", "fig3_cm_rf.png")):
        r = ho.loc[model]
        confusion(fname, int(r.TN), int(r.FP), int(r.FN), int(r.TP))
    roc()
    shap_bar()
    print("figures written to", C.FIGURES_DIR)


if __name__ == "__main__":
    main()
