"""Generate every figure used in the notebook & presentation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="talk")
PALETTE = {"M": "#d62728", "B": "#2ca02c", 1: "#d62728", 0: "#2ca02c"}

# ---------- Load ----------
df = pd.read_csv(ROOT / "data.csv")
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
df["target"] = (df["diagnosis"] == "M").astype(int)
features = [c for c in df.columns if c not in ("id", "diagnosis", "target")]

with open(ROOT / "results" / "results.json") as f:
    results = json.load(f)

# ---------- 1. Class distribution ----------
fig, ax = plt.subplots(figsize=(7, 5))
counts = df["diagnosis"].value_counts()
bars = ax.bar(counts.index, counts.values, color=[PALETTE["B"], PALETTE["M"]])
for b, v in zip(bars, counts.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 5,
            f"{v}\n({v / counts.sum():.1%})", ha="center", fontsize=12)
ax.set_title("Class Distribution (B = Benign, M = Malignant)")
ax.set_ylabel("Count")
ax.set_ylim(0, counts.max() * 1.15)
fig.tight_layout()
fig.savefig(FIG / "01_class_distribution.png", dpi=130)
plt.close(fig)

# ---------- 2. Correlation heatmap ----------
fig, ax = plt.subplots(figsize=(14, 12))
corr = df[features].corr()
sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, square=True,
            cbar_kws={"label": "Pearson r"}, ax=ax)
ax.set_title("Feature Correlation Heatmap (30 features)")
fig.tight_layout()
fig.savefig(FIG / "02_correlation_heatmap.png", dpi=110)
plt.close(fig)

# ---------- 3. Distributions of the most predictive features ----------
key_feats = ["radius_worst", "perimeter_worst", "area_worst",
             "concave points_worst", "concavity_mean", "concave points_mean"]
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, feat in zip(axes.ravel(), key_feats):
    for cls, color in [("B", PALETTE["B"]), ("M", PALETTE["M"])]:
        sns.kdeplot(df.loc[df["diagnosis"] == cls, feat], ax=ax,
                    fill=True, alpha=0.4, color=color, label=cls)
    ax.set_title(feat)
    ax.set_xlabel("")
    ax.legend(title="diagnosis", fontsize=9)
fig.suptitle("Distribution of Top-6 Discriminative Features by Class", y=1.02)
fig.tight_layout()
fig.savefig(FIG / "03_feature_distributions.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---------- 4. Boxplots ----------
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, feat in zip(axes.ravel(), key_feats):
    sns.boxplot(data=df, x="diagnosis", y=feat, ax=ax,
                palette={"B": PALETTE["B"], "M": PALETTE["M"]})
    ax.set_title(feat)
fig.suptitle("Boxplots: Benign vs Malignant", y=1.02)
fig.tight_layout()
fig.savefig(FIG / "04_boxplots.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---------- 5. Pairplot (subset) ----------
sub = df[["radius_worst", "concave points_worst", "area_worst",
          "perimeter_worst", "diagnosis"]]
g = sns.pairplot(sub, hue="diagnosis",
                 palette={"B": PALETTE["B"], "M": PALETTE["M"]},
                 plot_kws={"alpha": 0.6, "s": 22})
g.fig.suptitle("Pairwise Scatter — Top 4 Predictive Features", y=1.02)
g.fig.savefig(FIG / "05_pairplot.png", dpi=110, bbox_inches="tight")
plt.close("all")

# ---------- 6. PCA scatter (manual PCA via numpy) ----------
X = df[features].to_numpy()
X_std = (X - X.mean(axis=0)) / X.std(axis=0)
cov = np.cov(X_std.T)
eigvals, eigvecs = np.linalg.eigh(cov)
order = np.argsort(-eigvals)
eigvals = eigvals[order]
eigvecs = eigvecs[:, order]
proj = X_std @ eigvecs[:, :2]

fig, ax = plt.subplots(figsize=(8, 6))
for cls, color in [("B", PALETTE["B"]), ("M", PALETTE["M"])]:
    mask = df["diagnosis"] == cls
    ax.scatter(proj[mask, 0], proj[mask, 1], c=color, label=cls,
               alpha=0.7, s=35, edgecolor="white", linewidth=0.5)
explained = eigvals / eigvals.sum()
ax.set_xlabel(f"PC1 ({explained[0]:.1%} variance)")
ax.set_ylabel(f"PC2 ({explained[1]:.1%} variance)")
ax.set_title("PCA — First Two Principal Components")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "06_pca_scatter.png", dpi=130)
plt.close(fig)

# Scree plot (variance explained)
fig, ax = plt.subplots(figsize=(8, 5))
cum = np.cumsum(explained)
ax.bar(range(1, len(explained) + 1), explained, alpha=0.6, label="Individual")
ax.plot(range(1, len(explained) + 1), cum, "-o", color="black",
        label="Cumulative", markersize=4)
ax.axhline(0.9, ls="--", color="grey", alpha=0.7)
ax.set_xlabel("Principal Component")
ax.set_ylabel("Variance Explained")
ax.set_title("PCA Scree Plot")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "07_pca_scree.png", dpi=130)
plt.close(fig)

# ---------- 7. Model comparison bar chart ----------
test_res = results["test_results"]
cv_res = results["cv_results"]
models = list(test_res.keys())
metric_names = ["accuracy", "precision", "recall", "f1", "auc"]
x = np.arange(len(models))
width = 0.16

fig, ax = plt.subplots(figsize=(13, 6))
colors = sns.color_palette("Set2", n_colors=len(metric_names))
for i, met in enumerate(metric_names):
    vals = [test_res[m][met] for m in models]
    ax.bar(x + (i - 2) * width, vals, width, label=met, color=colors[i])
ax.set_xticks(x)
ax.set_xticklabels([m.replace(" ", "\n") for m in models], fontsize=10)
ax.set_ylim(0.85, 1.005)
ax.set_ylabel("Score")
ax.set_title("Model Comparison on Held-out Test Set")
ax.legend(loc="lower right", ncol=5, fontsize=10)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "08_model_comparison_test.png", dpi=130)
plt.close(fig)

# CV bar chart (with error bars)
fig, ax = plt.subplots(figsize=(13, 6))
for i, met in enumerate(metric_names):
    means = [cv_res[m][met][0] for m in models]
    stds = [cv_res[m][met][1] for m in models]
    ax.bar(x + (i - 2) * width, means, width, yerr=stds, capsize=3,
           label=met, color=colors[i])
ax.set_xticks(x)
ax.set_xticklabels([m.replace(" ", "\n") for m in models], fontsize=10)
ax.set_ylim(0.80, 1.02)
ax.set_ylabel("Score")
ax.set_title("Model Comparison — 10-Fold Stratified Cross-Validation (mean ± std)")
ax.legend(loc="lower right", ncol=5, fontsize=10)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "09_model_comparison_cv.png", dpi=130)
plt.close(fig)

# ---------- 8. ROC curves overlay ----------
fig, ax = plt.subplots(figsize=(8, 7))
for m, color in zip(models, sns.color_palette("tab10", len(models))):
    fpr = test_res[m]["roc"]["fpr"]
    tpr = test_res[m]["roc"]["tpr"]
    ax.plot(fpr, tpr, label=f"{m}  (AUC={test_res[m]['auc']:.3f})", color=color)
ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate (Recall)")
ax.set_title("ROC Curves — Test Set")
ax.legend(loc="lower right", fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "10_roc_curves.png", dpi=130)
plt.close(fig)

# ---------- 9. Confusion matrices grid ----------
fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4))
for ax, m in zip(axes, models):
    c = test_res[m]["confusion"]
    cm = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Pred B", "Pred M"],
                yticklabels=["True B", "True M"],
                ax=ax, cbar=False, annot_kws={"size": 14})
    ax.set_title(m.replace(" (bonus)", ""), fontsize=11)
fig.suptitle("Confusion Matrices on Test Set", y=1.04)
fig.tight_layout()
fig.savefig(FIG / "11_confusion_matrices.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ---------- 10. Feature importance (Random Forest) ----------
importance = results["rf_importance"]
imp_df = (pd.DataFrame(list(importance.items()), columns=["feature", "importance"])
            .sort_values("importance", ascending=True))
fig, ax = plt.subplots(figsize=(9, 11))
ax.barh(imp_df["feature"], imp_df["importance"], color="#4C72B0")
ax.set_title("Random Forest Feature Importance (split-count based)")
ax.set_xlabel("Relative importance")
fig.tight_layout()
fig.savefig(FIG / "12_feature_importance.png", dpi=130)
plt.close(fig)

# ---------- 11. Paper-vs-ours comparison ----------
paper_acc = {"Logistic Regression": 0.95, "Linear SVM": 0.98, "K-Nearest Neighbours": 0.94,
             "Random Forest": 0.96, "Gaussian Naive Bayes (bonus)": np.nan}
ours_acc = {m: test_res[m]["accuracy"] for m in models}
labels = [m for m in models if not np.isnan(paper_acc[m])]
x = np.arange(len(labels))
w = 0.35
fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(x - w / 2, [paper_acc[m] for m in labels], w,
       label="Paper (reported)", color="#7f7f7f")
ax.bar(x + w / 2, [ours_acc[m] for m in labels], w,
       label="Our implementation", color="#1f77b4")
for i, m in enumerate(labels):
    ax.text(i + w / 2, ours_acc[m] + 0.003, f"{ours_acc[m]:.3f}",
            ha="center", fontsize=9)
    ax.text(i - w / 2, paper_acc[m] + 0.003, f"{paper_acc[m]:.2f}",
            ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels([m.replace(" ", "\n") for m in labels], fontsize=10)
ax.set_ylim(0.85, 1.02)
ax.set_ylabel("Test Accuracy")
ax.set_title("Paper Benchmarks vs Our Re-implementation")
ax.legend(loc="lower right")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "13_paper_vs_ours.png", dpi=130)
plt.close(fig)

# ---------- 12. CRISP-DM diagram ----------
fig, ax = plt.subplots(figsize=(10, 10))
phases = ["Business\nUnderstanding", "Data\nUnderstanding", "Data\nPreparation",
          "Modeling", "Evaluation", "Deployment"]
colors_p = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]
n = len(phases)
angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n + 1)[:-1]
radius = 0.36
for i, (phase, c, angle) in enumerate(zip(phases, colors_p, angles)):
    x = 0.5 + radius * np.cos(angle)
    y = 0.5 + radius * np.sin(angle)
    circle = plt.Circle((x, y), 0.12, color=c, alpha=0.85, zorder=3)
    ax.add_patch(circle)
    ax.text(x, y, phase, ha="center", va="center", fontsize=11,
            color="white", fontweight="bold", zorder=4)
# arrows between phases
for i in range(n):
    a1 = angles[i]
    a2 = angles[(i + 1) % n]
    x1 = 0.5 + (radius - 0.13) * np.cos(a1 - 0.25)
    y1 = 0.5 + (radius - 0.13) * np.sin(a1 - 0.25)
    x2 = 0.5 + (radius - 0.13) * np.cos(a2 + 0.25)
    y2 = 0.5 + (radius - 0.13) * np.sin(a2 + 0.25)
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="#444", lw=2))
ax.text(0.5, 0.5, "DATA", ha="center", va="center", fontsize=18,
        fontweight="bold", color="#333")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("CRISP-DM Framework Applied to Breast Cancer Classification",
             fontsize=14, pad=18)
fig.tight_layout()
fig.savefig(FIG / "00_crispdm_diagram.png", dpi=130)
plt.close(fig)

print("All figures saved to:", FIG)
for p in sorted(FIG.glob("*.png")):
    print(" -", p.name)
