"""
Streamlit UI for the WBCD breast-cancer classifier (bonus task #4).

Run with:
    streamlit run app.py

Loads the joblib bundle saved at the end of the notebook
(`models/best_model.joblib`) and provides a single-page form so the user can
enter the 30 nuclear-shape features of a tumour sample and get a malignant /
benign prediction with a calibrated probability.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Breast Cancer Classifier — WBCD",
    page_icon="🎗️",
    layout="wide",
)

st.title("🎗️ Breast Cancer Diagnostic Predictor")
st.caption(
    "Re-implementation of the Wisconsin Breast Cancer Dataset study "
    "(CRISP-DM final project). The model below is loaded from "
    "`models/best_model.joblib`."
)

# ---------------------------------------------------------------------------
# Load model bundle
# ---------------------------------------------------------------------------
MODEL_PATH = Path(__file__).parent / "models" / "best_model.joblib"

if not MODEL_PATH.exists():
    st.error(
        f"Model file not found at `{MODEL_PATH}`.\n\n"
        "Please run the notebook (`breast_cancer_crispdm.ipynb`) end-to-end "
        "first — its last cell saves the model."
    )
    st.stop()


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


bundle = load_bundle()
pipeline = bundle["pipeline"]
feature_names: list[str] = bundle["feature_names"]
feature_means: dict[str, float] = bundle["feature_means"]
feature_stds: dict[str, float] = bundle["feature_stds"]
saved_metrics: dict[str, float] = bundle.get("metrics", {})

# Load full dataset to provide "preset" buttons & realistic ranges
DATA_PATH = Path(__file__).parent / "data.csv"
df_full = pd.read_csv(DATA_PATH)
df_full = df_full.loc[:, ~df_full.columns.str.contains("^Unnamed")]
sample_benign = df_full[df_full["diagnosis"] == "B"].iloc[0]
sample_malig  = df_full[df_full["diagnosis"] == "M"].iloc[0]

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("About this app")
    st.write(
        "Enter the 30 features of a single tumour sample. "
        "The model predicts whether the tumour is **Malignant (M)** "
        "or **Benign (B)**, with a probability."
    )
    st.divider()
    if saved_metrics:
        st.subheader("Held-out test performance")
        for k in ["accuracy", "precision", "recall", "f1", "auc"]:
            v = saved_metrics.get(k)
            if v is not None:
                st.metric(k.capitalize(), f"{v:.3f}")
    st.divider()
    st.subheader("Quick presets")
    preset = st.radio(
        "Load a real sample from the dataset:",
        ["(use means)", "Benign example", "Malignant example", "Random sample"],
        index=0,
    )
    if st.button("Reset all values to dataset means"):
        st.session_state["_preset"] = "(use means)"
        st.rerun()
    st.divider()
    threshold = st.slider(
        "Decision threshold for P(malignant)",
        min_value=0.05, max_value=0.95, value=0.50, step=0.05,
        help="Lower threshold → more sensitive (catches more cancers, more false alarms)."
    )

# Pick default values from preset
if preset == "Benign example":
    defaults = sample_benign[feature_names].to_dict()
elif preset == "Malignant example":
    defaults = sample_malig[feature_names].to_dict()
elif preset == "Random sample":
    defaults = df_full.sample(1, random_state=None)[feature_names].iloc[0].to_dict()
else:
    defaults = feature_means

# ---------------------------------------------------------------------------
# Input form — organised as 3 statistical blocks × 10 measurements
# ---------------------------------------------------------------------------
measurements = ["radius", "texture", "perimeter", "area",
                "smoothness", "compactness", "concavity",
                "concave points", "symmetry", "fractal_dimension"]
stat_blocks = ["mean", "se", "worst"]
stat_labels = {"mean": "Mean", "se": "Standard Error", "worst": "Worst"}

st.markdown("### Tumour feature inputs")
st.caption("Features are organised by statistic (mean / standard error / worst).")

values: dict[str, float] = {}
tabs = st.tabs([stat_labels[s] for s in stat_blocks])
for tab, stat in zip(tabs, stat_blocks):
    with tab:
        cols = st.columns(2)
        for i, m in enumerate(measurements):
            col_name = f"{m}_{stat}" if stat != "mean" else f"{m}_mean"
            # Match dataset naming
            if col_name not in feature_names:
                # e.g. 'concave points_mean' has a space
                col_name = f"{m}_{stat}"
            label = col_name.replace("_", " ")
            mean = feature_means.get(col_name, 0.0)
            std = feature_stds.get(col_name, 1.0)
            lo = max(0.0, float(mean - 4 * std))
            hi = float(mean + 4 * std)
            default = float(defaults.get(col_name, mean))
            default = max(lo, min(hi, default))
            with cols[i % 2]:
                values[col_name] = st.number_input(
                    label, min_value=lo, max_value=hi,
                    value=default, step=(hi - lo) / 200,
                    format="%.5f",
                    key=f"in_{col_name}_{preset}",
                )

# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
st.divider()
col1, col2 = st.columns([1, 2])
with col1:
    predict_btn = st.button("🔬 Predict", type="primary", use_container_width=True)
with col2:
    st.caption(
        "The model is a Pipeline(StandardScaler + tuned SVM-RBF). "
        "Scaling and prediction happen in a single call."
    )

if predict_btn:
    x = np.array([[values[f] for f in feature_names]])
    try:
        proba = float(pipeline.predict_proba(x)[0, 1])
    except AttributeError:
        # SVC without probability=True falls back to decision function squashed
        from scipy.special import expit  # type: ignore
        proba = float(expit(pipeline.decision_function(x))[0])

    is_malig = proba >= threshold

    st.markdown("## Prediction")
    a, b, c = st.columns(3)
    a.metric("P(Malignant)", f"{proba:.3f}")
    b.metric("Decision threshold", f"{threshold:.2f}")
    c.metric(
        "Predicted class",
        "🔴 Malignant" if is_malig else "🟢 Benign",
    )

    if is_malig:
        st.error(
            "⚠️ **Predicted MALIGNANT.** This is a screening signal only — "
            "a confirmatory clinical workup is required."
        )
    else:
        st.success(
            "✅ **Predicted BENIGN.** Probability of malignancy is below "
            f"the chosen threshold of {threshold:.2f}."
        )

    # Show how far each feature is from the dataset average (z-scores)
    z = np.array([
        (values[f] - feature_means[f]) / max(feature_stds[f], 1e-9)
        for f in feature_names
    ])
    z_df = (
        pd.DataFrame({"feature": feature_names, "z-score vs benign+malig mean": z})
        .assign(abs_z=lambda d: d["z-score vs benign+malig mean"].abs())
        .sort_values("abs_z", ascending=False)
        .drop(columns="abs_z")
        .head(10)
        .reset_index(drop=True)
    )
    with st.expander("Top 10 features that pushed the prediction (z-scores vs dataset mean)"):
        st.dataframe(z_df, use_container_width=True)

st.divider()
st.caption(
    "⚕️ **Disclaimer.** This tool is an academic re-implementation for a Data "
    "Mining course project. It is *not* a medical device and must never be used "
    "for actual diagnostic decisions."
)
