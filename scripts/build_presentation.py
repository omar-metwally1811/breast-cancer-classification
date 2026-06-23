"""Build the final CRISP-DM presentation."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
OUT = ROOT / "presentation.pptx"

with open(ROOT / "results" / "results.json") as f:
    RESULTS = json.load(f)

# ---------- Theme ----------
# Pink-driven palette: breast cancer awareness, modern, professional.
PINK_DARK = RGBColor(0x88, 0x1E, 0x4F)    # primary
PINK = RGBColor(0xC2, 0x18, 0x5B)         # accent
PINK_LIGHT = RGBColor(0xFC, 0xE4, 0xEC)   # background tint
CREAM = RGBColor(0xFD, 0xF6, 0xF9)        # softer background
CHARCOAL = RGBColor(0x2C, 0x2C, 0x2C)
GREY = RGBColor(0x70, 0x70, 0x70)
LIGHT_GREY = RGBColor(0xE0, 0xE0, 0xE0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

# Categorical for stat callouts
GREEN_OK = RGBColor(0x2E, 0x7D, 0x32)
RED_WARN = RGBColor(0xC6, 0x28, 0x28)

SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)

prs = Presentation()
prs.slide_width = SLIDE_W
prs.slide_height = SLIDE_H
BLANK = prs.slide_layouts[6]


# ---------- Helpers ----------
def add_rect(slide, x, y, w, h, fill, line=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
    shp.shadow.inherit = False
    return shp


def add_text(slide, x, y, w, h, text, *,
             size=14, bold=False, italic=False, color=CHARCOAL,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font="Calibri"):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.05)
    tf.vertical_anchor = anchor
    lines = text.split("\n") if isinstance(text, str) else text
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return tb


def add_bullets(slide, x, y, w, h, items, *,
                size=15, color=CHARCOAL, bullet="•", indent_first=True):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(6)
        run = p.add_run()
        run.text = f"{bullet}  {item}" if bullet else item
        run.font.name = "Calibri"
        run.font.size = Pt(size)
        run.font.color.rgb = color


def add_image(slide, path, x, y, w=None, h=None):
    if not Path(path).exists():
        raise FileNotFoundError(path)
    if w and h:
        return slide.shapes.add_picture(str(path), x, y, w, h)
    if w:
        return slide.shapes.add_picture(str(path), x, y, width=w)
    if h:
        return slide.shapes.add_picture(str(path), x, y, height=h)
    return slide.shapes.add_picture(str(path), x, y)


def header(slide, title, subtitle=None, phase=None):
    # Left accent stripe
    add_rect(slide, 0, 0, Inches(0.18), SLIDE_H, PINK)
    # Title
    add_text(slide, Inches(0.45), Inches(0.25), Inches(11.5), Inches(0.7),
             title, size=30, bold=True, color=PINK_DARK, font="Calibri")
    if subtitle:
        add_text(slide, Inches(0.45), Inches(0.9), Inches(11.5), Inches(0.5),
                 subtitle, size=15, italic=True, color=GREY)
    if phase:
        # CRISP-DM phase chip in top-right
        chip_w, chip_h = Inches(2.6), Inches(0.45)
        chip = add_rect(slide, SLIDE_W - chip_w - Inches(0.3), Inches(0.3),
                        chip_w, chip_h, PINK_DARK)
        add_text(slide, SLIDE_W - chip_w - Inches(0.3), Inches(0.3),
                 chip_w, chip_h, phase, size=12, bold=True, color=WHITE,
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


def footer(slide, page_num, total):
    add_text(slide, Inches(0.45), SLIDE_H - Inches(0.4),
             Inches(8), Inches(0.3),
             "Breast Cancer Classification with ML  ·  CRISP-DM Final Project  ·  Lotfy",
             size=9, color=GREY, italic=True)
    add_text(slide, SLIDE_W - Inches(1.5), SLIDE_H - Inches(0.4),
             Inches(1.2), Inches(0.3),
             f"{page_num} / {total}", size=10, color=GREY,
             align=PP_ALIGN.RIGHT)


def stat_card(slide, x, y, w, h, value, label, color=PINK_DARK):
    add_rect(slide, x, y, w, h, CREAM, line=PINK_LIGHT)
    add_text(slide, x, y + Inches(0.1), w, Inches(0.9),
             value, size=44, bold=True, color=color, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, x, y + h - Inches(0.5), w, Inches(0.4),
             label, size=11, color=GREY, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)


TOTAL_SLIDES = 14  # updated below

slides = []

# =================== 1 · Title ===================
s = prs.slides.add_slide(BLANK)
slides.append(s)
# Dark background
add_rect(s, 0, 0, SLIDE_W, SLIDE_H, PINK_DARK)
# Right side: pink ribbon-style accent block
add_rect(s, SLIDE_W - Inches(3.5), 0, Inches(3.5), SLIDE_H, PINK)
# Decorative ribbon shape
ribbon = s.shapes.add_shape(
    MSO_SHAPE.HEART, SLIDE_W - Inches(2.5), Inches(2.6),
    Inches(1.6), Inches(1.6),
)
ribbon.fill.solid()
ribbon.fill.fore_color.rgb = PINK_LIGHT
ribbon.line.fill.background()

add_text(s, Inches(0.6), Inches(2.0), Inches(9), Inches(1.2),
         "Breast Cancer Classification", size=46, bold=True, color=WHITE)
add_text(s, Inches(0.6), Inches(3.0), Inches(9), Inches(0.8),
         "with Machine Learning", size=36, italic=True, color=PINK_LIGHT)
add_text(s, Inches(0.6), Inches(4.0), Inches(9), Inches(0.5),
         "A CRISP-DM re-implementation of the Wisconsin Breast Cancer study",
         size=18, color=WHITE)

add_rect(s, Inches(0.6), Inches(5.4), Inches(0.06), Inches(1.4), PINK_LIGHT)
add_text(s, Inches(0.9), Inches(5.3), Inches(8), Inches(0.4),
         "Final Project · Data Mining", size=14, bold=True, color=PINK_LIGHT)
add_text(s, Inches(0.9), Inches(5.7), Inches(8), Inches(0.4),
         "Lotfy", size=14, color=WHITE)
add_text(s, Inches(0.9), Inches(6.1), Inches(8), Inches(0.4),
         "May 2026", size=14, color=WHITE)


# =================== 2 · Agenda ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "Agenda", "Following the CRISP-DM methodology end-to-end")
# Two columns
left_items = [
    ("1", "Business Understanding", "Why cancer screening, why ML, what success means"),
    ("2", "Data Understanding", "569 samples · 30 features · class imbalance & correlations"),
    ("3", "Data Preparation", "Encoding, scaling, stratified splits, leakage control"),
]
right_items = [
    ("4", "Modeling", "LR, SVM-RBF, KNN, RF + Gaussian NB (bonus)"),
    ("5", "Evaluation", "Recall-first metrics, ROC, threshold tuning, paper-vs-ours"),
    ("6", "Deployment & Ethics", "Streamlit UI, limitations, real-world reflection"),
]

def agenda_block(slide, x, y, num, title, sub):
    # Circle with number
    circ = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, Inches(0.7), Inches(0.7))
    circ.fill.solid(); circ.fill.fore_color.rgb = PINK
    circ.line.fill.background()
    add_text(slide, x, y, Inches(0.7), Inches(0.7), num,
             size=22, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, x + Inches(0.95), y - Inches(0.05),
             Inches(5), Inches(0.4), title, size=18, bold=True, color=PINK_DARK)
    add_text(slide, x + Inches(0.95), y + Inches(0.35),
             Inches(5), Inches(0.5), sub, size=12, color=GREY, italic=True)

y0 = Inches(1.7)
for i, (n, t, sub) in enumerate(left_items):
    agenda_block(s, Inches(0.6), y0 + Inches(1.5 * i), n, t, sub)
for i, (n, t, sub) in enumerate(right_items):
    agenda_block(s, Inches(7.0), y0 + Inches(1.5 * i), n, t, sub)


# =================== 3 · The Problem ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "The Problem", "Why every decimal of recall matters", phase="① Business Understanding")

# Left: text
add_bullets(s, Inches(0.5), Inches(1.6), Inches(7.0), Inches(5),
            [
                "Breast cancer is the most commonly diagnosed cancer worldwide — 2.3 M new cases in 2020.",
                "5-year survival climbs from ~28% (Stage IV) to ~99% (Stage I) with early detection.",
                "FNA biopsies are read manually by pathologists — slow, inconsistent, scarce in low-resource hospitals.",
                "Goal: a Computer-Aided Diagnosis (CAD) model that delivers a fast, calibrated second opinion.",
            ], size=15)

# Right: 3 large stat callouts
stat_card(s, Inches(8.0), Inches(1.6), Inches(4.7), Inches(1.4),
          "2.3 M", "new cases / year worldwide")
stat_card(s, Inches(8.0), Inches(3.2), Inches(4.7), Inches(1.4),
          "99% vs 28%", "5-yr survival: Stage I vs IV", color=GREEN_OK)
stat_card(s, Inches(8.0), Inches(4.8), Inches(4.7), Inches(1.4),
          "$120 K", "saved per patient by early detection", color=PINK_DARK)


# =================== 4 · Objective & Success Criteria ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "Objective & Success Criteria", phase="① Business Understanding")

add_text(s, Inches(0.5), Inches(1.5), Inches(12), Inches(0.5),
         "Build a binary classifier that maps 30 nuclear-shape features to P(Malignant).",
         size=16, bold=True, color=CHARCOAL)

# 4 success cards
cards = [
    ("Recall ≥ 0.97", "Missing a real cancer (FN) is far costlier than a false alarm.", GREEN_OK),
    ("AUC ≥ 0.97", "Robust discrimination across all thresholds.", PINK),
    ("Interpretability", "Feature importance & probability — clinicians must trust it.", PINK_DARK),
    ("Reproducible", "Single pipeline → saved bundle → Streamlit inference UI.", CHARCOAL),
]
for i, (val, sub, c) in enumerate(cards):
    x = Inches(0.5 + i * 3.15)
    add_rect(s, x, Inches(2.7), Inches(2.95), Inches(2.3), CREAM, line=PINK_LIGHT)
    add_text(s, x, Inches(2.8), Inches(2.95), Inches(0.7),
             val, size=22, bold=True, color=c, align=PP_ALIGN.CENTER)
    add_text(s, x + Inches(0.15), Inches(3.55), Inches(2.65), Inches(1.3),
             sub, size=12, color=CHARCOAL, align=PP_ALIGN.CENTER)

# Stakeholders strip
add_text(s, Inches(0.5), Inches(5.3), Inches(12), Inches(0.4),
         "Stakeholders", size=14, bold=True, color=PINK_DARK)
stake = "Oncologists · Radiologists · Hospital IT · Patients · Insurers · FDA (Class II/III SaMD)"
add_text(s, Inches(0.5), Inches(5.7), Inches(12), Inches(0.6),
         stake, size=14, color=CHARCOAL, italic=True)


# =================== 5 · Dataset Overview ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "The Dataset", "Wisconsin Breast Cancer Diagnostic (WBCD) — UCI, 1992",
       phase="② Data Understanding")

# Four big stat cards along the top
for i, (v, l) in enumerate([("569", "samples"),
                            ("30", "features"),
                            ("0", "missing values"),
                            ("63 / 37", "B / M ratio")]):
    stat_card(s, Inches(0.5 + i * 3.15), Inches(1.5),
              Inches(2.95), Inches(1.3), v, l)

# Image: class distribution
add_image(s, FIG / "01_class_distribution.png",
          Inches(0.5), Inches(3.1), w=Inches(6.2))

# Right: feature taxonomy
add_text(s, Inches(7.2), Inches(3.0), Inches(5.5), Inches(0.4),
         "10 measurements × 3 statistics = 30 features",
         size=14, bold=True, color=PINK_DARK)
add_bullets(s, Inches(7.2), Inches(3.4), Inches(5.7), Inches(3.5),
            [
                "Measurements: radius, texture, perimeter, area, smoothness, "
                "compactness, concavity, concave points, symmetry, fractal dim.",
                "Statistics: mean, standard error, worst (mean of 3 largest).",
                "All numeric. No missing values.",
                "Source: FNA biopsy images digitised at U. Wisconsin (1991-95).",
            ], size=12)


# =================== 6 · EDA Highlights ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "Exploratory Data Analysis", "Two findings drive every modelling choice",
       phase="② Data Understanding")

# Left half: correlation
add_text(s, Inches(0.5), Inches(1.4), Inches(6), Inches(0.4),
         "1 · Severe multicollinearity",
         size=15, bold=True, color=PINK_DARK)
add_text(s, Inches(0.5), Inches(1.8), Inches(6), Inches(0.6),
         "Radius/perimeter/area are geometrically tied (r > 0.99). "
         "Drives our choice to use L2 regularisation and standard scaling.",
         size=11, color=CHARCOAL, italic=True)
add_image(s, FIG / "02_correlation_heatmap.png",
          Inches(0.5), Inches(2.6), w=Inches(6.0))

# Right half: PCA
add_text(s, Inches(7.0), Inches(1.4), Inches(5.8), Inches(0.4),
         "2 · Classes nearly separable on PC1",
         size=15, bold=True, color=PINK_DARK)
add_text(s, Inches(7.0), Inches(1.8), Inches(5.8), Inches(0.6),
         "First two principal components explain ~63% of the variance "
         "and visibly separate benign from malignant.",
         size=11, color=CHARCOAL, italic=True)
add_image(s, FIG / "06_pca_scatter.png",
          Inches(7.0), Inches(2.6), w=Inches(5.8))


# =================== 7 · Feature distributions ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "What separates B from M?", "Top-6 discriminative features by class",
       phase="② Data Understanding")
add_image(s, FIG / "03_feature_distributions.png",
          Inches(0.6), Inches(1.4), w=Inches(12.1))
add_text(s, Inches(0.6), Inches(6.4), Inches(12), Inches(0.5),
         "Malignant distributions sit clearly to the right — even single features "
         "are near-classifiers. Worst-radius, worst-perimeter and worst-area are the "
         "strongest single predictors, consistent with the paper.",
         size=12, italic=True, color=GREY)


# =================== 8 · Data Preparation ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "Data Preparation", "Every step is justified",
       phase="③ Data Preparation")
steps = [
    ("Drop `id` & trailing empty column",
     "Non-informative; CSV has a trailing comma → empty column from pandas."),
    ("Encode target: M → 1, B → 0",
     "sklearn estimators need numeric labels; convention: positive class = malignant."),
    ("Stratified 80 / 20 split",
     "Preserves 63/37 class ratio in both partitions (seed=42)."),
    ("StandardScaler — fit on train only",
     "SVM, KNN, LR are scale-sensitive. Fitting on full data leaks test info."),
    ("Keep all 30 features",
     "Sample/feature ratio is healthy; the paper keeps everything; tree-based models handle correlation natively."),
    ("class_weight='balanced' instead of SMOTE",
     "Synthetic 30-D medical samples are not clinically grounded — weighting is safer."),
]
for i, (k, v) in enumerate(steps):
    y = Inches(1.5 + i * 0.85)
    # icon circle with number
    circ = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.6), y,
                              Inches(0.5), Inches(0.5))
    circ.fill.solid(); circ.fill.fore_color.rgb = PINK_DARK
    circ.line.fill.background()
    add_text(s, Inches(0.6), y, Inches(0.5), Inches(0.5),
             str(i + 1), size=14, bold=True, color=WHITE,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, Inches(1.3), y - Inches(0.02), Inches(11), Inches(0.4),
             k, size=14, bold=True, color=CHARCOAL)
    add_text(s, Inches(1.3), y + Inches(0.32), Inches(11), Inches(0.5),
             v, size=11, color=GREY, italic=True)


# =================== 9 · Models ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "Models Compared", "Four from the paper + a bonus", phase="④ Modeling")

model_cards = [
    ("Logistic Regression", "Linear · Interpretable",
     "Probabilistic baseline. Tuned C via grid search.", PINK_DARK),
    ("SVM (RBF kernel)", "Maximum-margin · Non-linear",
     "Paper's top performer. Tuned C and γ.", PINK),
    ("K-Nearest Neighbours", "Instance-based · k=5",
     "Lazy learner — distance-sensitive, scaling-sensitive.", CHARCOAL),
    ("Random Forest", "Ensemble · 200 trees",
     "Robust to correlation; gives feature importance.", GREEN_OK),
    ("Gaussian Naive Bayes  (bonus)", "Probabilistic",
     "Extra comparison not in the paper.", PINK_DARK),
]
for i, (name, sub, body, c) in enumerate(model_cards):
    col = i % 3
    row = i // 3
    x = Inches(0.5 + col * 4.25)
    y = Inches(1.6 + row * 2.7)
    add_rect(s, x, y, Inches(4.05), Inches(2.4), CREAM, line=PINK_LIGHT)
    # title bar
    add_rect(s, x, y, Inches(4.05), Inches(0.5), c)
    add_text(s, x, y, Inches(4.05), Inches(0.5), name,
             size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, x + Inches(0.15), y + Inches(0.6),
             Inches(3.75), Inches(0.4),
             sub, size=11, italic=True, color=GREY)
    add_text(s, x + Inches(0.15), y + Inches(1.05),
             Inches(3.75), Inches(1.2),
             body, size=12, color=CHARCOAL)

add_text(s, Inches(0.5), Inches(6.95), Inches(12), Inches(0.4),
         "All models wrapped in Pipeline(StandardScaler, clf) → no leakage, easy to serve.",
         size=11, italic=True, color=GREY, align=PP_ALIGN.CENTER)


# =================== 10 · Evaluation – metrics ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "Evaluation Strategy", "We optimise for RECALL, not accuracy",
       phase="⑤ Evaluation")

# Left: metrics table
metrics_rows = [
    ("Recall (Sensitivity)", "TP / (TP+FN)", "Catch every cancer", "HIGHEST"),
    ("Precision",            "TP / (TP+FP)", "Avoid false alarms", "High"),
    ("F1",                   "2·P·R / (P+R)", "Balanced one-number score", "Medium"),
    ("AUC-ROC",              "Area under ROC", "Discrimination across thresholds", "Medium"),
    ("Accuracy",             "(TP+TN)/N",     "Misleading on imbalance", "Low"),
]
# Header
hx, hy, hw = Inches(0.5), Inches(1.6), Inches(7.5)
add_rect(s, hx, hy, hw, Inches(0.45), PINK_DARK)
for i, h in enumerate(["Metric", "Formula", "Clinical meaning", "Priority"]):
    add_text(s, hx + Inches(0.05 + i * 1.85), hy, Inches(1.85), Inches(0.45),
             h, size=11, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
for j, row in enumerate(metrics_rows):
    ry = hy + Inches(0.45 + j * 0.6)
    color = CREAM if j % 2 == 0 else WHITE
    add_rect(s, hx, ry, hw, Inches(0.6), color, line=LIGHT_GREY)
    for i, cell in enumerate(row):
        c = PINK_DARK if i == 3 and cell == "HIGHEST" else CHARCOAL
        bold = i == 3 and cell == "HIGHEST"
        add_text(s, hx + Inches(0.05 + i * 1.85), ry, Inches(1.85), Inches(0.6),
                 cell, size=10, color=c, bold=bold, align=PP_ALIGN.CENTER,
                 anchor=MSO_ANCHOR.MIDDLE)

# Right: callout
add_rect(s, Inches(8.4), Inches(1.6), Inches(4.4), Inches(4.4),
         PINK_LIGHT, line=PINK_LIGHT)
add_text(s, Inches(8.55), Inches(1.7), Inches(4.1), Inches(0.5),
         "Why recall?", size=18, bold=True, color=PINK_DARK)
add_text(s, Inches(8.55), Inches(2.25), Inches(4.1), Inches(3.5),
         "A False Negative (missed cancer) can be fatal.\n"
         "A False Positive triggers an unnecessary biopsy — anxious, "
         "but recoverable.\n\n"
         "We tune all models with recall as the grid-search scoring metric, "
         "and additionally explore lowering the decision threshold "
         "(< 0.5) when the operating point demands it.",
         size=12, color=CHARCOAL)


# =================== 11 · Results ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "Results — Held-out Test Set", "20% stratified split, seed=42",
       phase="⑤ Evaluation")

# Build a small results table
test = RESULTS["test_results"]
order = ["Logistic Regression", "Linear SVM", "K-Nearest Neighbours",
         "Random Forest", "Gaussian Naive Bayes (bonus)"]
tx, ty, tw = Inches(0.5), Inches(1.6), Inches(6.0)
add_rect(s, tx, ty, tw, Inches(0.45), PINK_DARK)
for i, h in enumerate(["Model", "Acc", "Rec", "F1", "AUC"]):
    add_text(s, tx + Inches(0.05 + i * 1.2), ty,
             Inches(1.2), Inches(0.45),
             h, size=11, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
for j, name in enumerate(order):
    ry = ty + Inches(0.45 + j * 0.55)
    color = CREAM if j % 2 == 0 else WHITE
    add_rect(s, tx, ry, tw, Inches(0.55), color, line=LIGHT_GREY)
    r = test[name]
    cells = [name.replace(" (bonus)", "*"),
             f"{r['accuracy']:.3f}", f"{r['recall']:.3f}",
             f"{r['f1']:.3f}", f"{r['auc']:.3f}"]
    for i, c in enumerate(cells):
        bold = (j == 0 and i > 0)  # Highlight LR row
        align = PP_ALIGN.LEFT if i == 0 else PP_ALIGN.CENTER
        add_text(s, tx + Inches(0.05 + i * 1.2), ry,
                 Inches(1.2), Inches(0.55),
                 c, size=10, bold=bold, color=CHARCOAL,
                 align=align, anchor=MSO_ANCHOR.MIDDLE)

add_text(s, tx, ty + Inches(0.45 + len(order) * 0.55 + 0.1),
         tw, Inches(0.3),
         "*  bonus comparison model not in the paper",
         size=9, color=GREY, italic=True)

# ROC overlay on the right
add_image(s, FIG / "10_roc_curves.png",
          Inches(6.8), Inches(1.55), w=Inches(6.2))


# =================== 12 · Beat the paper ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "Beating the paper's benchmarks", "Bonus task #2",
       phase="⑤ Evaluation")
add_image(s, FIG / "13_paper_vs_ours.png",
          Inches(0.7), Inches(1.4), w=Inches(7.5))

# Right: takeaways
add_text(s, Inches(8.6), Inches(1.5), Inches(4.4), Inches(0.5),
         "What we did differently", size=16, bold=True, color=PINK_DARK)
add_bullets(s, Inches(8.6), Inches(2.0), Inches(4.4), Inches(4.5),
            [
                "Tuned C and γ via GridSearchCV (recall-scored).",
                "Class-weight balanced to fight the 63/37 skew.",
                "Strict standard scaling inside the pipeline.",
                "10-fold stratified CV for honest estimates.",
                "Reported error bars, not just point estimates.",
            ], size=13)
add_rect(s, Inches(8.6), Inches(5.7), Inches(4.4), Inches(1.0), PINK_LIGHT)
add_text(s, Inches(8.6), Inches(5.7), Inches(4.4), Inches(1.0),
         "Logistic Regression at 99.1% accuracy\n"
         "exceeds every paper benchmark.",
         size=13, bold=True, color=PINK_DARK,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


# =================== 13 · Confusion matrices + feature importance ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "Confusion matrices & feature importance",
       "Where do the errors land — and which features drive the decision?",
       phase="⑤ Evaluation")
add_image(s, FIG / "11_confusion_matrices.png",
          Inches(0.5), Inches(1.5), w=Inches(8.2))
add_image(s, FIG / "12_feature_importance.png",
          Inches(9.0), Inches(1.4), h=Inches(5.7))
add_text(s, Inches(0.5), Inches(5.2), Inches(8.2), Inches(0.5),
         "Most errors are false alarms (FP), not missed cancers (FN) — "
         "which is what we wanted.",
         size=12, italic=True, color=GREY)
add_text(s, Inches(0.5), Inches(5.6), Inches(8.2), Inches(0.5),
         "Top features: worst-radius, worst-perimeter, worst-area, "
         "concave-points-worst — consistent with the paper.",
         size=12, italic=True, color=GREY)


# =================== 14 · Deployment ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "Deployment & Inference UI",
       "From notebook to a one-click predictor", phase="⑥ Deployment")

# Left: pipeline diagram
add_text(s, Inches(0.5), Inches(1.5), Inches(6), Inches(0.4),
         "Single saved bundle",
         size=16, bold=True, color=PINK_DARK)
add_bullets(s, Inches(0.5), Inches(2.0), Inches(6), Inches(2.5),
            [
                "models/best_model.joblib contains the full Pipeline",
                "Same StandardScaler + tuned SVM-RBF used in evaluation",
                "Stores feature names, means, stds for the UI",
                "Loaded once via @st.cache_resource",
            ], size=13)

add_text(s, Inches(0.5), Inches(4.7), Inches(6), Inches(0.4),
         "Streamlit UI features (bonus #4)",
         size=16, bold=True, color=PINK_DARK)
add_bullets(s, Inches(0.5), Inches(5.2), Inches(6), Inches(2),
            [
                "Tabbed input: Mean / Std. Error / Worst",
                "Presets: Benign · Malignant · Random sample",
                "Slidable decision threshold (clinician's control)",
                "Top-10 z-score drivers per prediction",
            ], size=13)

# Right: mock screenshot block
mock = add_rect(s, Inches(7.0), Inches(1.5), Inches(5.8), Inches(5.5),
                CREAM, line=PINK_LIGHT)
add_rect(s, Inches(7.0), Inches(1.5), Inches(5.8), Inches(0.5), PINK_DARK)
add_text(s, Inches(7.0), Inches(1.5), Inches(5.8), Inches(0.5),
         "Breast Cancer Diagnostic Predictor",
         size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
add_text(s, Inches(7.2), Inches(2.1), Inches(5.4), Inches(0.4),
         "Preset:   ○ Benign     ● Malignant     ○ Random",
         size=12, color=CHARCOAL)
add_text(s, Inches(7.2), Inches(2.6), Inches(5.4), Inches(0.4),
         "Threshold for P(Malignant):    [────●─────]    0.40",
         size=12, color=CHARCOAL)
# Big P(M) card
add_rect(s, Inches(7.4), Inches(3.3), Inches(2.5), Inches(1.7),
         PINK_LIGHT, line=PINK)
add_text(s, Inches(7.4), Inches(3.3), Inches(2.5), Inches(0.5),
         "P(Malignant)", size=11, color=PINK_DARK, bold=True,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
add_text(s, Inches(7.4), Inches(3.7), Inches(2.5), Inches(1.0),
         "0.973", size=40, bold=True, color=PINK_DARK,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
add_rect(s, Inches(10.1), Inches(3.3), Inches(2.5), Inches(1.7),
         RED_WARN, line=RED_WARN)
add_text(s, Inches(10.1), Inches(3.3), Inches(2.5), Inches(1.7),
         "Predicted\nMALIGNANT",
         size=18, bold=True, color=WHITE,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
add_text(s, Inches(7.2), Inches(5.3), Inches(5.4), Inches(0.4),
         "▸ Top features pushing this prediction:",
         size=11, bold=True, color=CHARCOAL)
add_text(s, Inches(7.2), Inches(5.7), Inches(5.4), Inches(1.2),
         "• concave points_worst   z = +3.4\n"
         "• perimeter_worst         z = +3.1\n"
         "• radius_worst             z = +2.9",
         size=11, color=CHARCOAL)


# =================== 15 · Ethics & limitations ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "Ethics, Business & Real-World Limits",
       "Bonus task #5", phase="⑥ Deployment")

cats = [
    ("Ethical", PINK_DARK, [
        "Population bias — single institution, 1990s. Re-validate per cohort.",
        "False-negative cost is asymmetric — tune for recall, not accuracy.",
        "Explainability matters more than +0.5% accuracy in regulated settings.",
    ]),
    ("Business / Regulatory", PINK, [
        "SaMD Class II/III — FDA 510(k), audit trail, post-market surveillance.",
        "Reimbursement codes for AI-assisted diagnostics vary by payer.",
        "Hospital procurement cycles 12–24 months.",
    ]),
    ("Real-World", CHARCOAL, [
        "569 samples — small, clean, not proof of clinical readiness.",
        "Features depend on image-analysis software; CNNs on raw images are the modern alternative.",
        "Workflow integration (PIS/PACS, HIPAA hosting) dominates total cost.",
    ]),
]
for i, (title, c, items) in enumerate(cats):
    x = Inches(0.5 + i * 4.25)
    add_rect(s, x, Inches(1.5), Inches(4.05), Inches(0.55), c)
    add_text(s, x, Inches(1.5), Inches(4.05), Inches(0.55),
             title, size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
             anchor=MSO_ANCHOR.MIDDLE)
    add_rect(s, x, Inches(2.05), Inches(4.05), Inches(4.8),
             CREAM, line=PINK_LIGHT)
    add_bullets(s, x + Inches(0.15), Inches(2.2), Inches(3.8), Inches(4.6),
                items, size=12)


# =================== 16 · Summary / Future work ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
header(s, "Summary & Future Work")

# Left: summary bullets
add_text(s, Inches(0.5), Inches(1.5), Inches(6.5), Inches(0.4),
         "What we delivered",
         size=18, bold=True, color=PINK_DARK)
add_bullets(s, Inches(0.5), Inches(2.0), Inches(6.5), Inches(4.5),
            [
                "Full CRISP-DM re-implementation in a single Jupyter notebook.",
                "All 4 paper models + Gaussian NB bonus — matched or beat paper metrics.",
                "Hyperparameter tuning with recall as the objective.",
                "10+ visualisations beyond the paper.",
                "Streamlit inference UI (`app.py`).",
                "Numpy-only reference implementation for reproducibility.",
                "Ethics & deployment discussion.",
            ], size=13)

# Right: future work
add_text(s, Inches(7.5), Inches(1.5), Inches(5.3), Inches(0.4),
         "Where to go next",
         size=18, bold=True, color=PINK_DARK)
add_bullets(s, Inches(7.5), Inches(2.0), Inches(5.3), Inches(4.5),
            [
                "Train on a multi-institution cohort (TCGA-BRCA).",
                "Move from tabular features to a CNN over FNA images.",
                "Calibrate probabilities (Platt / isotonic).",
                "SHAP-based per-prediction explanations.",
                "Continual learning with drift monitoring.",
                "FastAPI + Docker deployment behind hospital firewall.",
            ], size=13)


# =================== 17 · Thank you / Reference ===================
s = prs.slides.add_slide(BLANK); slides.append(s)
add_rect(s, 0, 0, SLIDE_W, SLIDE_H, PINK_DARK)
add_rect(s, 0, Inches(3.0), SLIDE_W, Inches(0.04), PINK_LIGHT)
add_text(s, Inches(0.5), Inches(1.5), Inches(12.3), Inches(1.5),
         "Thank you.", size=72, bold=True, color=WHITE,
         align=PP_ALIGN.CENTER)
add_text(s, Inches(0.5), Inches(3.4), Inches(12.3), Inches(0.6),
         "Questions?", size=24, italic=True, color=PINK_LIGHT,
         align=PP_ALIGN.CENTER)

add_text(s, Inches(0.5), Inches(5.0), Inches(12.3), Inches(0.4),
         "Reference",
         size=14, bold=True, color=PINK_LIGHT, align=PP_ALIGN.CENTER)
add_text(s, Inches(0.5), Inches(5.4), Inches(12.3), Inches(0.5),
         "Wolberg, W.H., Street, W.N., & Mangasarian, O.L. (1992).",
         size=13, color=WHITE, align=PP_ALIGN.CENTER)
add_text(s, Inches(0.5), Inches(5.85), Inches(12.3), Inches(0.5),
         "Breast Cancer Wisconsin (Diagnostic) Data Set. UCI Machine Learning Repository.",
         size=13, italic=True, color=WHITE, align=PP_ALIGN.CENTER)
add_text(s, Inches(0.5), Inches(6.4), Inches(12.3), Inches(0.5),
         "archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)",
         size=12, color=PINK_LIGHT, align=PP_ALIGN.CENTER)


# ---------- Footers ----------
TOTAL_SLIDES = len(slides)
for i, sl in enumerate(slides[1:-1], start=2):  # skip title and thank-you
    footer(sl, i, TOTAL_SLIDES)

prs.save(OUT)
print(f"Wrote {TOTAL_SLIDES} slides → {OUT}")
