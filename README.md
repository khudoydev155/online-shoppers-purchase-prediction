# Predicting Online Shopping Purchases (`Revenue`)

**Course:** Machine Learning & Artificial Intelligence — Turin Polytechnic University in Tashkent (TTPU)  
**Project Topic:** A.1 — Supervised Binary Classification on UCI Online Shoppers Purchasing Intention  
**Models Compared:** Majority-Class Baseline (`DummyClassifier`), **Logistic Regression**, **Support Vector Machine (SVM-RBF + Platt Calibration)**, and **Random Forest**

---

## 1. Dataset Source & Overview

- **Source:** UCI Machine Learning Repository — *Online Shoppers Purchasing Intention Dataset*  
  URL: https://archive.ics.uci.edu/dataset/468  
  Reference: Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). *Neural Computing and Applications*, 31(10), 6893–6908.
- **Local Data File:** `online+shoppers+purchasing+intention+dataset/online_shoppers_intention.csv`
- **Size & Target:** `12,330` recorded browsing sessions, `17` candidate predictors, `1` binary target (`Revenue`). After removing `125` exact duplicate zero-duration bounce sessions (preventing train–test duplicate overlap), `12,205` unique sessions remain (`10,297` negative / `84.37%`, `1,908` positive / `15.63%`, imbalance ratio `5.4:1`).

---

## 2. Repository Structure

```text
course_project/
├── online+shoppers+purchasing+intention+dataset/
│   └── online_shoppers_intention.csv          # Raw UCI dataset
├── src/
│   ├── config.py                              # Paths, feature groups, random seed (42), palette
│   ├── preprocessing.py                       # Deduplication, row-wise feature engineering, ColumnTransformer
│   ├── eda.py                                 # Statistical tests (Mann-Whitney U, Chi2) + Figures 1–4
│   ├── models.py                              # Validation curves, 5-fold GridSearchCV, held-out test eval + Figures 5–8
│   ├── experiments.py                         # 3 independent experiments + error/calibration analysis + Figures 9–10
│   └── run_all.py                             # Single-command end-to-end pipeline runner
├── outputs/
│   ├── figures/                               # High-resolution (300 DPI) PNG figures (fig01–fig10)
│   └── results/                               # JSON/CSV metrics, curves, feature importances, error tables
├── Online_Shoppers_Purchasing_Intention.ipynb # Executed end-to-end Jupyter Notebook
├── Online_Shoppers_Purchasing_Intention_Report.pdf        # Academic Report (9 pages)
├── Online_Shoppers_Purchasing_Intention_Presentation.pdf  # Presentation Slides (13 slides, 16:9)
├── TEAM_CONTRIBUTION.md                       # Member roles and AI/external tool disclosure
├── requirements.txt                           # Pinned Python dependencies
└── README.md                                  # Reproduction instructions and project summary
```

---

## 3. Environment Setup & Reproducing All Results

### Step 1: Create a virtual environment and install dependencies

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(Alternatively, with `uv`: `uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt`)*

### Step 2: Run the complete reproducible pipeline

Setting `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` prevents BLAS thread oversubscription during parallel `joblib` cross-validation:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python -m src.run_all
```

This single command deterministically (`RANDOM_STATE = 42`) reproduces:
1. All EDA statistical tables (`outputs/results/eda_summary.json`) and Figures 1–4 (`outputs/figures/fig01..04.png`).
2. Hyperparameter validation curves, 5-fold Stratified `GridSearchCV` tuning, held-out test metrics (`outputs/results/model_comparison.csv`, `modeling_summary.json`), and Figures 5–8.
3. Three independent experiments (`PageValues` ablation, Class Imbalance & Out-of-Fold threshold tuning, Chronological Q4 shift), McNemar tests, error anatomy (`outputs/results/experiments_summary.json`), and Figures 9–10.

### Step 3: Open or re-execute the Jupyter Notebook

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 jupyter nbconvert --to notebook --execute --inplace Online_Shoppers_Purchasing_Intention.ipynb
# Or interactively:
jupyter notebook Online_Shoppers_Purchasing_Intention.ipynb
```

---

## 4. Key Summary Results (Held-Out Test Set, `n = 2,441`)

| Model | CV F1 | Test Precision | Test Recall | Test F1 | ROC-AUC | PR-AUC | Brier Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy (Majority Baseline) | 0.000 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1565 | 0.1565 |
| Logistic Regression (`C=0.01`, `balanced`) | 0.661 | 0.5560 | **0.8194** | 0.6624 | 0.9275 | 0.6882 | 0.1084 |
| SVM (`RBF`, `C=2.0`, `gamma=0.01`, Platt) | 0.673 | 0.5888 | 0.7984 | 0.6778 | 0.9269 | 0.6869 | 0.0783 |
| **Random Forest** (`350 trees`, `min_samples_leaf=3`) | **0.688** | **0.6476** | 0.7120 | **0.6783** | **0.9308** | **0.7462** | **0.0741** |

- **With OOF Threshold Tuning (Experiment 2, unweighted RF at `tau* = 0.36`):** Test F1 improves to **0.6824** with **PR-AUC = 0.7509** (and **0.6839** under train-only `SMOTE`).
- **Statistical Significance:** Random Forest outperforms Logistic Regression (`p = 1.95e-6`) and SVM (`p = 0.0047`) via paired McNemar tests.
