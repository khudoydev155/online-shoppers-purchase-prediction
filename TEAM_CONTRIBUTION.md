# Team Contribution Statement

- **Course:** Machine Learning & Artificial Intelligence (TTPU)
- **Project Topic:** A.1 — Predicting Online Shopping Purchases (`Revenue`)
- **Dataset:** UCI Machine Learning Repository — Online Shoppers Purchasing Intention (12,330 sessions)
- **Group ID:** `Group 01`

---

## 1. Team Member Responsibilities

| Team Member | Role & Primary Responsibilities | Key Deliverables Owned |
|---|---|---|
| **Muhammad Xudoyberganov** | Problem formulation, exploratory data analysis (EDA), statistical hypothesis testing, feature engineering (`src/eda.py`, `src/preprocessing.py`), repository & reproducibility setup | EDA summary, Figures 1–4, dataset preparation, leakage checks, `README.md` & `src/run_all.py` |
| **Suhrob Jumanazrov** | Model development, 5-fold stratified CV hyperparameter tuning, held-out test evaluation & interpretability (`src/models.py`, `Online_Shoppers_Purchasing_Intention.ipynb`) | Baseline, Logistic Regression, SVM, Random Forest tuning, Figures 5–8, executed notebook |
| **Mumtoz Otaxonov** | Independent experiments (`PageValues` ablation, imbalance/threshold tuning, temporal shift), error & calibration analysis, academic report & presentation (`src/experiments.py`) | Figures 9–10, Report PDF (9 pages), Presentation PDF (13 slides) |

All group members reviewed the entire codebase, verified reproducibility from start to finish, and prepared jointly for the 15-minute presentation and 5-minute Q&A defense.

---

## 2. External Libraries & AI Assistance Disclosure

In accordance with the course guidelines requiring disclosure of substantial external or AI assistance:

- **Open-Source Software & Libraries:** `scikit-learn` (pipelines, `ColumnTransformer`, `LogisticRegression`, `SVC`, `CalibratedClassifierCV`, `RandomForestClassifier`, `GridSearchCV`, metrics), `imbalanced-learn` (`SMOTE` inside CV training folds), `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`, and `jupyter`/`nbconvert`.
- **Dataset & Domain Literature:** UCI Machine Learning Repository (*Online Shoppers Purchasing Intention*, Sakar et al., 2019, *Neural Computing and Applications*).
- **AI Coding & Writing Assistance:** AI assistance was used to help structure the modular Python pipeline (`src/`), design clean matplotlib/seaborn visualization layouts, draft documentation templates, and verify leakage-free `Pipeline` encapsulation. All experiments, parameter choices, metrics, error interpretations, and final conclusions were executed, inspected, and verified directly on the dataset.
