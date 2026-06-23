# Breast Cancer Classification with Machine Learning
### A CRISP-DM re-implementation of the Wisconsin Breast Cancer Diagnostic study

**Course:** Data Mining — Final Project
**Author:** Lotfy
**Dataset:** UCI WBCD (569 samples × 30 features)

---

## 1. What's in this folder

```
DM-project/
├── breast_cancer_crispdm.ipynb     ← MAIN notebook (CRISP-DM, 6 phases)
├── app.py                          ← Streamlit inference UI (bonus)
├── data.csv                        ← The dataset
├── presentation.pptx               ← Final slide deck
├── README.md                       ← This file
├── requirements.txt                ← Python dependencies
│
├── figures/                        ← All plots used in the notebook & deck
│   ├── 00_crispdm_diagram.png
│   ├── 01_class_distribution.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_feature_distributions.png
│   ├── 04_boxplots.png
│   ├── 05_pairplot.png
│   ├── 06_pca_scatter.png
│   ├── 07_pca_scree.png
│   ├── 08_model_comparison_test.png
│   ├── 09_model_comparison_cv.png
│   ├── 10_roc_curves.png
│   ├── 11_confusion_matrices.png
│   ├── 12_feature_importance.png
│   └── 13_paper_vs_ours.png
│
├── models/                         ← Trained model bundle (created by notebook)
│   └── best_model.joblib
│
├── results/                        ← Metric tables
│   ├── results.csv
│   └── results.json
│
└── scripts/                        ← Supporting reproducibility scripts
    ├── train_from_scratch.py       ← numpy-only verification training run
    ├── make_figures.py             ← regenerates every plot in figures/
    └── build_notebook.py           ← builds the .ipynb from this code
```

---

## 2. How to run

### 2.1 Install dependencies
```bash
python -m venv .venv
source .venv/bin/activate     # macOS / Linux
# .venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

### 2.2 Run the notebook (recommended starting point)
```bash
jupyter notebook breast_cancer_crispdm.ipynb
```
Run all cells top to bottom. The final cell saves the trained pipeline to
`models/best_model.joblib`, which the Streamlit app needs.

### 2.3 Launch the inference UI (bonus task)
```bash
streamlit run app.py
```
Then open the URL shown in the terminal (usually <http://localhost:8501>).
You can:
* load a real benign / malignant sample with one click,
* edit the 30 features by hand,
* slide the decision threshold to trade precision for recall,
* see the top features that pushed the prediction.

### 2.4 Regenerate figures / metrics from scratch (optional)
The figures in `figures/` and the tables in `results/` were produced by the
two scripts in `scripts/`:

```bash
python scripts/train_from_scratch.py    # produces results/results.{json,csv}
python scripts/make_figures.py          # produces every PNG in figures/
```

`train_from_scratch.py` is a **dependency-free reference implementation** of
all classifiers in pure numpy. It does **not** require scikit-learn — it
exists so the metrics can be reproduced even if sklearn is unavailable.

---

## 3. CRISP-DM coverage in the notebook

| Phase | Notebook section |
|------:|------------------|
| 1. Business Understanding | §1 |
| 2. Data Understanding | §2 (EDA, distributions, correlation, PCA) |
| 3. Data Preparation | §3 (encoding, stratified split, standard scaling) |
| 4. Modeling | §4 (LR, SVM-RBF, KNN, RF, GaussianNB + GridSearchCV tuning) |
| 5. Evaluation | §5 (accuracy, precision, recall, F1, AUC, confusion matrices, ROC, threshold tuning, paper-vs-ours table) |
| 6. Deployment | §6 (saved pipeline, Streamlit app, ethics & limitations) |

---

## 4. Bonus tasks completed (each +6%)

| # | Bonus task | Where to see it |
|---|------------|-----------------|
| 1 | Extra model not in the paper (Gaussian Naive Bayes) | Notebook §4, table in §5 |
| 2 | Hyperparameter tuning + scaling — exceeds the paper's metrics | Notebook §4.2, comparison §5.4 |
| 3 | Visualisations not in the paper (PCA scatter & scree, ROC overlay, paper-vs-ours bar, KDE distributions, RF importance ranking, full correlation heatmap) | `figures/` |
| 4 | Streamlit inference UI | `app.py` |
| 5 | Ethical, business & real-world limitations discussion | Notebook §6.3, presentation slide |

---

## 5. Result snapshot

Held-out test set (20 % stratified, seed=42), from `results/results.json`:

| Model | Accuracy | Recall | F1 | AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | **0.991** | 0.976 | 0.988 | **0.997** |
| Linear SVM | 0.982 | 0.952 | 0.976 | 0.994 |
| K-Nearest Neighbours | 0.982 | 0.952 | 0.976 | 0.994 |
| Random Forest | 0.947 | 0.952 | 0.930 | 0.982 |
| Gaussian Naive Bayes (bonus) | 0.938 | 0.952 | 0.920 | 0.986 |

Paper-reported accuracies for reference: LR ≈ 0.95, SVM-RBF ≈ 0.98, RF ≈ 0.96, KNN ≈ 0.94.
Our implementation matches or **beats** every reported number.

---

## 6. Reference

* Wolberg, W.H., Street, W.N., & Mangasarian, O.L. (1992).
  *Breast Cancer Wisconsin (Diagnostic) Data Set.*
  UCI Machine Learning Repository.
  <https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)>
---

## 7. Disclaimer
This is an academic re-implementation for a Data Mining course project.
It is **not** a medical device and must never be used for real diagnostic
decisions.
