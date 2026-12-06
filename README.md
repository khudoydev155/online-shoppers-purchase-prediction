<div align="center">

# 🛒 Online Shoppers Purchasing Intention Prediction

**Supervised Binary Classification & Comparative ML Study (`Dummy` vs. `Logistic Regression` vs. `SVM` vs. `Random Forest`)**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/UCI_Dataset-12%2C330_Sessions-0F766E?style=for-the-badge)](https://archive.ics.uci.edu/dataset/468)
[![Best PR-AUC](https://img.shields.io/badge/Best_PR--AUC-0.7525-1B365D?style=for-the-badge)](#3-comparative-model-evaluation-held-out-test-n--2441)
[![Best ROC-AUC](https://img.shields.io/badge/Best_ROC--AUC-0.9308-1B365D?style=for-the-badge)](#3-comparative-model-evaluation-held-out-test-n--2441)

*Turin Polytechnic University in Tashkent (TTPU) — Machine Learning & Artificial Intelligence Course Project (Topic A.1)*  
**Group 01:** Muhammad Xudoyberganov · Suhrob Jumanazrov · Mumtoz Otaxonov

[📓 Jupyter Notebook](./Online_Shoppers_Purchasing_Intention.ipynb) · [📄 Academic Report (PDF)](./Online_Shoppers_Purchasing_Intention_Report.pdf) · [📊 Presentation Slides (PDF)](./Online_Shoppers_Purchasing_Intention_Presentation.pdf)

</div>

---

## 📌 Project Overview

E-commerce platforms need to distinguish **high-intent shoppers** from casual browsers in real time so promotional nudges target likely converters without wasting discounts. Using the **UCI Online Shoppers Purchasing Intention** dataset (`12,330` sessions, `17` candidate predictors, binary target `Revenue`), this project implements a **leakage-free, reproducible ML pipeline** comparing a majority-class baseline against three supervised learning families:

- **Majority Baseline (`DummyClassifier`)** — exposes the *accuracy paradox* (`84.35%` accuracy with `0.000` F1 under 5.4:1 class imbalance).
- **Logistic Regression** — L2-regularized linear log-odds model (`C = 0.01`, `class_weight='balanced'`).
- **Support Vector Machine (`SVM-RBF`)** — margin-based kernel classifier (`C = 2.0`, `gamma = 0.01`) with 3-fold Platt sigmoid probability calibration.
- **Random Forest** — 350-tree bagged ensemble (`min_samples_leaf = 3`, `max_features = 'sqrt'`) capturing non-linear behavioral interactions.

### ✨ Key Findings at a Glance
- **Winner:** **Random Forest** achieves the strongest probability ranking and calibration (**PR-AUC = `0.7462`** balanced / **`0.7525`** unweighted, **ROC-AUC = `0.9308`**, **Brier = `0.0741`** balanced / **`0.0694`** unweighted), significantly outperforming Logistic Regression ($p = 1.95 \times 10^{-6}$) and SVM ($p = 0.0047$) via paired McNemar tests.
- **ROC-AUC vs. PR-AUC:** While all three models achieve ~`0.93` ROC-AUC, Precision–Recall curves expose Random Forest's **+5.8 percentage-point PR-AUC lead** and **40.8% reduction in false alarms** compared to Logistic Regression (`148` vs. `250` false positives).
- **Three Independent Experiments:**
  1. **Pre-Checkout (`PageValues`) Ablation:** Removing `PageValues` drops PR-AUC by ~49% (`0.746 → 0.381` for RF), proving 80.6% of purchases rely on late-session valued page visits.
  2. **Imbalance vs. Out-of-Fold Thresholding:** Tuning the decision threshold on CV out-of-fold probabilities ($\tau^* = 0.37$ on unweighted RF) lifts Test F1 to **`0.6842`** while preserving peak **`0.7525`** PR-AUC—outperforming `class_weight='balanced'` probability distortion.
  3. **Chronological Q4 Shift (`Feb–Sep → Oct–Dec`):** Under unseen holiday traffic (`Nov` peak = `25.5%` conversion), Random Forest keeps top ranking (`PR-AUC = 0.6710`), whereas Logistic Regression preserves higher fixed-threshold recall (`F1 = 0.6617`).

---

## 📊 Visual Highlights

### 1. Model Comparison (ROC, Precision–Recall & Held-Out Metrics)
<p align="center">
  <img src="outputs/figures/fig06_model_comparison.png" alt="Model Comparison ROC and PR Curves" width="95%">
</p>

### 2. Exploratory Data Analysis & Seasonality
<p align="center">
  <img src="outputs/figures/fig01_eda_target_temporal.png" alt="Target Distribution and Monthly Conversion" width="95%">
</p>

### 3. Feature Importance & Directional Log-Odds
<p align="center">
  <img src="outputs/figures/fig08_feature_importance.png" alt="Feature Importance and LR Coefficients" width="95%">
</p>

### 4. Independent Experiments (Ablation, Thresholding & Temporal Shift)
<p align="center">
  <img src="outputs/figures/fig09_independent_experiments.png" alt="Three Independent Experiments" width="95%">
</p>

---

## 🔬 Methodology & Leakage-Free Pipeline

1. **Data Integrity & Deduplication:** `12,330` raw rows (`0` missing values) contain `125` exact duplicate zero-duration bounce sessions (`Revenue = FALSE`). Removing duplicates before splitting prevents train–test overlap, leaving **`12,205` unique sessions** (`10,297` negative / `84.37%`, `1,908` positive / `15.63%`).
2. **Row-Wise Domain Engineering (Zero Cross-Sample Leakage):** Added `Total_Pages`, `Total_Duration`, `Avg_Duration_Per_Page`, `Product_Page_Share`, `Exit_Bounce_Diff`, and `Has_PageValues`.
3. **Nominal Code Recasting:** `OperatingSystems`, `Browser`, `Region`, and `TrafficType` are integer-encoded *nominal* identifiers—cast to strings and one-hot encoded (`min_frequency=0.01`) rather than treated as ordinal numbers.
4. **Strict Split & `Pipeline` Encapsulation:** Stratified `80%` Development (`n = 9,764`) / `20%` untouched Held-Out Test (`n = 2,441`). All transformations (`log1p`, `StandardScaler`, `OneHotEncoder` producing `64` encoded dimensions, and `SMOTE` in Exp. 2) are fit strictly on CV training folds inside `scikit-learn` / `imblearn` pipelines.

---

## 📈 Comparative Model Evaluation (Held-Out Test, `n = 2,441`)

| Model | Tuned Hyperparameters | CV F1 | Precision | Recall | Test F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Dummy (Majority)** | `strategy='most_frequent'` | 0.000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1565 | 0.1565 |
| **Logistic Regression** | `C=0.01`, `class_weight='balanced'` | 0.661 | 0.5560 | **0.8194** | 0.6624 | 0.9275 | 0.6882 | 0.1084 |
| **SVM (RBF, Platt)** | `C=2.0`, `gamma=0.01`, `balanced` + Platt | 0.673 | 0.5888 | 0.7984 | 0.6778 | 0.9269 | 0.6869 | 0.0783 |
| **Random Forest** | `350 trees`, `min_samples_leaf=3`, `sqrt`, `balanced_subsample` | **0.688** | **0.6476** | 0.7120 | **0.6783** | **0.9308** | **0.7462** | **0.0741** |

- **With OOF Threshold Tuning (Exp. 2, unweighted RF at $\tau^* = 0.37$):** Test F1 = **`0.6842`**, PR-AUC = **`0.7525`** (`0.6898` under train-only `SMOTE`).

---

## 🗂️ Repository Structure

```text
online-shoppers-purchase-prediction/
├── online+shoppers+purchasing+intention+dataset/
│   └── online_shoppers_intention.csv                   # Raw UCI dataset (12,330 sessions)
├── src/
│   ├── config.py                                       # Paths, feature groups, seed (42), palette
│   ├── preprocessing.py                                # Deduplication, feature engineering, ColumnTransformer
│   ├── eda.py                                          # Statistical tests & Figures 1–4
│   ├── models.py                                       # Validation curves, 5-fold GridSearchCV, Figures 5–8
│   ├── experiments.py                                  # 3 independent experiments, error analysis, Figures 9–10
│   └── run_all.py                                      # End-to-end pipeline runner
├── outputs/
│   ├── figures/                                        # 10 publication-grade PNG figures (300 DPI)
│   └── results/                                        # JSON/CSV metrics, curves, feature importances
├── Online_Shoppers_Purchasing_Intention.ipynb          # Executed Jupyter Notebook (all outputs inline)
├── Online_Shoppers_Purchasing_Intention_Report.pdf     # 9-page Academic Report (PDF)
├── Online_Shoppers_Purchasing_Intention_Presentation.pdf # 13-slide Widescreen Presentation (PDF)
├── TEAM_CONTRIBUTION.md                                # Member roles & external/AI disclosure
├── requirements.txt                                    # Pinned Python dependencies
└── README.md
```

---

## 🚀 Quickstart & Reproducibility

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/khudoydev155/online-shoppers-purchase-prediction.git
cd online-shoppers-purchase-prediction

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the Full End-to-End Pipeline
```bash
PYTHONPATH=. python -u -m src.run_all
```
This deterministically (`RANDOM_STATE = 42`) reproduces all EDA statistics, hyperparameter curves, `GridSearchCV` tuning, held-out test evaluations, the 3 independent experiments, and all 10 figures in `outputs/figures/`.

### 3. Execute / Inspect the Jupyter Notebook
```bash
jupyter notebook Online_Shoppers_Purchasing_Intention.ipynb
```

---

## 📚 Dataset & References
- **Dataset:** [UCI Machine Learning Repository — Online Shoppers Purchasing Intention](https://archive.ics.uci.edu/dataset/468)
- **Original Paper:** Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks.* Neural Computing and Applications, 31(10), 6893–6908.
