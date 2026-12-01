# Team Contribution Statement

- **Course:** Machine Learning & Artificial Intelligence (TTPU)
- **Project Topic:** A.1 — Predicting Online Shopping Purchases (`Revenue`)
- **Dataset:** UCI Machine Learning Repository — Online Shoppers Purchasing Intention (12,330 sessions)
- **Group ID:** `GroupXX` *(Replace with your official LMS group number before zipping)*

---

## 1. Team Member Responsibilities

> **Note:** Update the table below with your actual 2–3 group member names and exact split of responsibilities prior to LMS submission.

| Team Member | Role & Primary Responsibilities | Key Deliverables Owned |
|---|---|---|
| **[Member 1 Name]** | Problem formulation, exploratory data analysis (EDA), statistical hypothesis testing, feature engineering (`src/eda.py`, `src/preprocessing.py`) | EDA summary, Figures 1–4, dataset preparation & leakage checks |
| **[Member 2 Name]** | Model development, 5-fold stratified CV hyperparameter tuning, held-out test evaluation & interpretability (`src/models.py`, Jupyter Notebook) | Baseline, Logistic Regression, SVM, Random Forest tuning, Figures 5–8 |
| **[Member 3 Name]** *(or shared if 2 members)* | Independent experiments (`PageValues` ablation, imbalance/threshold tuning, temporal shift), error analysis, academic report & presentation (`src/experiments.py`) | Figures 9–10, Report PDF (6–10 pages), Presentation PDF (10–15 slides) |

All group members reviewed the entire codebase, verified reproducibility from start to finish, and prepared jointly for the 15-minute presentation and 5-minute Q&A defense.

---

## 2. External Libraries & AI Assistance Disclosure

In accordance with the course guidelines requiring disclosure of substantial external or AI assistance:

- **Open-Source Software & Libraries:** `scikit-learn` (pipelines, `ColumnTransformer`, `LogisticRegression`, `SVC`, `CalibratedClassifierCV`, `RandomForestClassifier`, `GridSearchCV`, metrics), `imbalanced-learn` (`SMOTE` inside CV training folds), `pandas`, `numpy`, `scipy`, `matplotlib`, `seaborn`, and `jupyter`/`nbconvert`.
- **Dataset & Domain Literature:** UCI Machine Learning Repository (*Online Shoppers Purchasing Intention*, Sakar et al., 2019, *Neural Computing and Applications*).
- **AI Coding & Writing Assistance:** AI assistance was used to help structure the modular Python pipeline (`src/`), design clean matplotlib/seaborn visualization layouts, draft documentation templates, and verify leakage-free `Pipeline` encapsulation. All experiments, parameter choices, metrics, error interpretations, and final conclusions were executed, inspected, and verified directly on the dataset.
