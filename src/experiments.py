"""Independent experiments and held-out error / calibration analysis.

Experiments:
1. PageValues Ablation (Full session vs. pre-checkout behavioral signals only).
2. Class Imbalance & Decision Threshold Optimization (Default vs Balanced vs SMOTE vs OOF-Threshold).
3. Temporal Generalization (Training on Feb-Sep vs. testing on Q4 peak Oct-Dec).
Plus: Calibration curves, McNemar's paired test, and FP/FN behavioral segment error analysis.
"""

from __future__ import annotations

import json
from typing import Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import chi2
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.config import CV_SPLITS, FIGURES_DIR, MODEL_COLORS, PALETTE, RANDOM_STATE, RESULTS_DIR, TARGET_COL
from src.models import compute_classification_metrics
from src.preprocessing import build_preprocessor, engineer_session_features, load_raw_data


def _build_base_estimators(best_params: dict | None = None) -> Dict[str, tuple[bool, object]]:
    """Return clean (scale_numeric, estimator) templates matching tuned hyperparameters."""
    lr_c = 1.0
    svm_c, svm_gamma, svm_kernel = 1.0, "scale", "rbf"
    rf_depth, rf_leaf, rf_n, rf_mf = 12, 3, 300, "sqrt"

    if best_params:
        lr_p = best_params.get("Logistic Regression", {}).get("best_params", {})
        lr_c = lr_p.get("clf__C", lr_c)

        svm_p = best_params.get("SVM (RBF)", {}).get("best_params", {})
        svm_c = svm_p.get("clf__C", svm_c)
        svm_gamma = svm_p.get("clf__gamma", svm_gamma)
        svm_kernel = svm_p.get("clf__kernel", svm_kernel)

        rf_p = best_params.get("Random Forest", {}).get("best_params", {})
        rf_depth = rf_p.get("clf__max_depth", rf_depth)
        rf_leaf = rf_p.get("clf__min_samples_leaf", rf_leaf)
        rf_n = rf_p.get("clf__n_estimators", rf_n)
        rf_mf = rf_p.get("clf__max_features", rf_mf)

    svm_kwargs = {"C": svm_c, "kernel": svm_kernel, "cache_size": 500, "random_state": RANDOM_STATE}
    if svm_kernel == "rbf":
        svm_kwargs["gamma"] = svm_gamma

    return {
        "Logistic Regression": (
            True,
            LogisticRegression(C=lr_c, max_iter=3000, random_state=RANDOM_STATE),
        ),
        "SVM (RBF)": (
            True,
            CalibratedClassifierCV(SVC(**svm_kwargs), cv=3, method="sigmoid", ensemble=False),
        ),
        "Random Forest": (
            False,
            RandomForestClassifier(
                n_estimators=rf_n,
                max_depth=rf_depth,
                min_samples_leaf=rf_leaf,
                max_features=rf_mf,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    }


def experiment_pagevalues_ablation(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    full_summary: pd.DataFrame,
    tuning_logs: dict,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Experiment 1: Compare Full Features vs Pre-Checkout Features (no PageValues)."""
    # Use balanced weights matching typical deployment tuning
    specs = _build_base_estimators(tuning_logs)
    rows = []
    rf_nopv_perm = pd.DataFrame()

    X_dev_nopv = X_dev.drop(columns=["PageValues", "Has_PageValues"])
    X_test_nopv = X_test.drop(columns=["PageValues", "Has_PageValues"])

    for name, (scale_num, base_clf) in specs.items():
        # Match balanced class_weight if selected in tuning
        best_cw = tuning_logs.get(name, {}).get("best_params", {}).get("clf__class_weight", "balanced")
        if name == "SVM (RBF)":
            svm_p = tuning_logs.get(name, {}).get("best_params", {})
            svm_kwargs = {
                "C": svm_p.get("clf__C", 1.0),
                "kernel": svm_p.get("clf__kernel", "rbf"),
                "class_weight": best_cw,
                "cache_size": 500,
                "random_state": RANDOM_STATE,
            }
            if svm_kwargs["kernel"] == "rbf":
                svm_kwargs["gamma"] = svm_p.get("clf__gamma", "scale")
            clf = CalibratedClassifierCV(SVC(**svm_kwargs), cv=3, method="sigmoid", ensemble=False)
        elif name == "Logistic Regression":
            clf = LogisticRegression(
                C=tuning_logs.get(name, {}).get("best_params", {}).get("clf__C", 1.0),
                class_weight=best_cw,
                max_iter=3000,
                random_state=RANDOM_STATE,
            )
        else:
            rf_p = tuning_logs.get(name, {}).get("best_params", {})
            clf = RandomForestClassifier(
                n_estimators=rf_p.get("clf__n_estimators", 300),
                max_depth=rf_p.get("clf__max_depth", 12),
                min_samples_leaf=rf_p.get("clf__min_samples_leaf", 3),
                max_features=rf_p.get("clf__max_features", "sqrt"),
                class_weight=best_cw,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )

        pipe_nopv = Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=scale_num, include_page_values=False)),
                ("clf", clf),
            ]
        )
        pipe_nopv.fit(X_dev_nopv, y_dev)
        prob_nopv = pipe_nopv.predict_proba(X_test_nopv)[:, 1]
        pred_nopv = pipe_nopv.predict(X_test_nopv)
        m_nopv = compute_classification_metrics(y_test, pred_nopv, prob_nopv)

        full_row = full_summary.loc[full_summary["model"] == name].iloc[0]
        rows.append(
            {
                "model": name,
                "setting": "Full Features",
                "precision": float(full_row["test_precision"]),
                "recall": float(full_row["test_recall"]),
                "f1": float(full_row["test_f1"]),
                "roc_auc": float(full_row["test_roc_auc"]),
                "pr_auc": float(full_row["test_pr_auc"]),
            }
        )
        rows.append(
            {
                "model": name,
                "setting": "Without PageValues",
                "precision": m_nopv["precision"],
                "recall": m_nopv["recall"],
                "f1": m_nopv["f1"],
                "roc_auc": m_nopv["roc_auc"],
                "pr_auc": m_nopv["pr_auc"],
            }
        )

        if name == "Random Forest":
            perm = permutation_importance(
                pipe_nopv,
                X_test_nopv,
                y_test,
                scoring="average_precision",
                n_repeats=10,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            rf_nopv_perm = (
                pd.DataFrame(
                    {
                        "feature": X_test_nopv.columns,
                        "importance_mean": perm.importances_mean,
                        "importance_std": perm.importances_std,
                    }
                )
                .sort_values("importance_mean", ascending=False)
                .reset_index(drop=True)
            )

    return pd.DataFrame(rows), rf_nopv_perm


def experiment_imbalance_and_threshold(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: StratifiedKFold,
    tuning_logs: dict,
) -> tuple[pd.DataFrame, Dict[str, dict]]:
    """Experiment 2: Default vs Balanced vs SMOTE (inside CV) vs OOF-Threshold optimization."""
    rows: List[dict] = []
    threshold_curves: Dict[str, dict] = {}
    taus = np.linspace(0.05, 0.90, 86)

    lr_c = tuning_logs.get("Logistic Regression", {}).get("best_params", {}).get("clf__C", 1.0)
    svm_p = tuning_logs.get("SVM (RBF)", {}).get("best_params", {})
    svm_c = svm_p.get("clf__C", 1.0)
    svm_g = svm_p.get("clf__gamma", "scale")
    svm_k = svm_p.get("clf__kernel", "rbf")
    rf_p = tuning_logs.get("Random Forest", {}).get("best_params", {})

    def _make_svm(cw=None):
        kw = {"C": svm_c, "kernel": svm_k, "class_weight": cw, "cache_size": 500, "random_state": RANDOM_STATE}
        if svm_k == "rbf":
            kw["gamma"] = svm_g
        return CalibratedClassifierCV(SVC(**kw), cv=3, method="sigmoid", ensemble=False)

    model_builders = {
        "Logistic Regression": (
            True,
            lambda cw: LogisticRegression(C=lr_c, class_weight=cw, max_iter=3000, random_state=RANDOM_STATE),
        ),
        "SVM (RBF)": (True, _make_svm),
        "Random Forest": (
            False,
            lambda cw: RandomForestClassifier(
                n_estimators=rf_p.get("clf__n_estimators", 300),
                max_depth=rf_p.get("clf__max_depth", 12),
                min_samples_leaf=rf_p.get("clf__min_samples_leaf", 3),
                max_features=rf_p.get("clf__max_features", "sqrt"),
                class_weight=cw,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        ),
    }

    for name, (scale_num, builder) in model_builders.items():
        # 1. Default unweighted (tau = 0.50) + 4. OOF Threshold Tuning on unweighted probabilities
        pipe_default = Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=scale_num)),
                ("clf", builder(None)),
            ]
        )
        oof_prob = cross_val_predict(
            pipe_default, X_dev, y_dev, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        oof_f1s = [f1_score(y_dev, (oof_prob >= t).astype(int)) for t in taus]
        best_tau = float(taus[int(np.argmax(oof_f1s))])

        pipe_default.fit(X_dev, y_dev)
        test_prob = pipe_default.predict_proba(X_test)[:, 1]

        m_def = compute_classification_metrics(y_test, (test_prob >= 0.50).astype(int), test_prob)
        rows.append({"model": name, "strategy": "Unweighted (t=0.50)", "threshold": 0.50, **m_def})

        m_opt = compute_classification_metrics(y_test, (test_prob >= best_tau).astype(int), test_prob)
        rows.append({"model": name, "strategy": "OOF Threshold Tuned", "threshold": best_tau, **m_opt})

        test_f1_curve = [float(f1_score(y_test, (test_prob >= t).astype(int))) for t in taus]
        threshold_curves[name] = {
            "taus": taus,
            "oof_f1": np.array(oof_f1s),
            "test_f1": np.array(test_f1_curve),
            "best_tau": best_tau,
            "test_f1_at_best_tau": m_opt["f1"],
        }

        # 2. Balanced class weights (tau = 0.50)
        pipe_bal = Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=scale_num)),
                ("clf", builder("balanced")),
            ]
        )
        pipe_bal.fit(X_dev, y_dev)
        prob_bal = pipe_bal.predict_proba(X_test)[:, 1]
        pred_bal = pipe_bal.predict(X_test)
        m_bal = compute_classification_metrics(y_test, pred_bal, prob_bal)
        rows.append({"model": name, "strategy": "Class Weight Balanced", "threshold": 0.50, **m_bal})

        # 3. SMOTE oversampling strictly inside pipeline (fit only on train!)
        pipe_smote = ImbPipeline(
            [
                ("prep", build_preprocessor(scale_numeric=scale_num)),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("clf", builder(None)),
            ]
        )
        pipe_smote.fit(X_dev, y_dev)
        prob_smote = pipe_smote.predict_proba(X_test)[:, 1]
        pred_smote = pipe_smote.predict(X_test)
        m_smote = compute_classification_metrics(y_test, pred_smote, prob_smote)
        rows.append({"model": name, "strategy": "SMOTE (Train-Only)", "threshold": 0.50, **m_smote})

    return pd.DataFrame(rows), threshold_curves


def experiment_temporal_generalization(tuning_logs: dict) -> pd.DataFrame:
    """Experiment 3: Train on Feb-Sep (n=7,011) and test on Q4 peak Oct-Dec (n=5,194)."""
    raw_df = load_raw_data().drop_duplicates().reset_index(drop=True)
    feat_df = engineer_session_features(raw_df)

    early_months = {"Feb", "Mar", "May", "June", "Jul", "Aug", "Sep"}
    q4_months = {"Oct", "Nov", "Dec"}

    train_mask = feat_df["Month"].isin(early_months)
    test_mask = feat_df["Month"].isin(q4_months)

    X_early = feat_df.loc[train_mask].drop(columns=[TARGET_COL])
    y_early = feat_df.loc[train_mask, TARGET_COL]
    X_q4 = feat_df.loc[test_mask].drop(columns=[TARGET_COL])
    y_q4 = feat_df.loc[test_mask, TARGET_COL]

    specs = _build_base_estimators(tuning_logs)
    rows = []

    for name, (scale_num, _) in specs.items():
        best_cw = tuning_logs.get(name, {}).get("best_params", {}).get("clf__class_weight", "balanced")
        if name == "Logistic Regression":
            clf = LogisticRegression(
                C=tuning_logs[name]["best_params"].get("clf__C", 1.0),
                class_weight=best_cw,
                max_iter=3000,
                random_state=RANDOM_STATE,
            )
        elif name == "SVM (RBF)":
            svm_p = tuning_logs[name]["best_params"]
            kw = {
                "C": svm_p.get("clf__C", 1.0),
                "kernel": svm_p.get("clf__kernel", "rbf"),
                "class_weight": best_cw,
                "cache_size": 500,
                "random_state": RANDOM_STATE,
            }
            if kw["kernel"] == "rbf":
                kw["gamma"] = svm_p.get("clf__gamma", "scale")
            clf = CalibratedClassifierCV(SVC(**kw), cv=3, method="sigmoid", ensemble=False)
        else:
            rf_p = tuning_logs[name]["best_params"]
            clf = RandomForestClassifier(
                n_estimators=rf_p.get("clf__n_estimators", 300),
                max_depth=rf_p.get("clf__max_depth", 12),
                min_samples_leaf=rf_p.get("clf__min_samples_leaf", 3),
                max_features=rf_p.get("clf__max_features", "sqrt"),
                class_weight=best_cw,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )

        pipe = Pipeline([("prep", build_preprocessor(scale_numeric=scale_num)), ("clf", clf)])
        pipe.fit(X_early, y_early)

        prob_q4 = pipe.predict_proba(X_q4)[:, 1]
        pred_q4 = pipe.predict(X_q4)
        m_q4 = compute_classification_metrics(y_q4, pred_q4, prob_q4)
        rows.append(
            {
                "model": name,
                "split": "Temporal (Train Feb-Sep -> Test Oct-Dec)",
                "n_train": int(len(X_early)),
                "n_test": int(len(X_q4)),
                "train_pos_rate": float(y_early.mean()),
                "test_pos_rate": float(y_q4.mean()),
                **m_q4,
            }
        )

    return pd.DataFrame(rows)


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Compute exact/continuity-corrected McNemar test between two classifiers."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b = int(np.sum(correct_a & ~correct_b))  # A right, B wrong
    c = int(np.sum(~correct_a & correct_b))  # A wrong, B right
    denom = b + c
    stat = ((abs(b - c) - 1) ** 2) / denom if denom > 0 else 0.0
    p_val = float(1.0 - chi2.cdf(stat, df=1)) if denom > 0 else 1.0
    return {"a_only_correct": b, "b_only_correct": c, "chi2_stat": float(stat), "p_value": p_val}


def analyze_errors(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    detailed_artifacts: dict,
) -> tuple[pd.DataFrame, dict]:
    """Profile FP/FN/TP/TN behavioral segments for Random Forest and run McNemar tests."""
    rf_pred = detailed_artifacts["Random Forest"]["test_pred"]
    rf_prob = detailed_artifacts["Random Forest"]["test_prob"]

    err_df = X_test.copy()
    err_df["y_true"] = y_test.values
    err_df["y_pred"] = rf_pred
    err_df["y_prob"] = rf_prob

    conditions = [
        (err_df["y_true"] == 1) & (err_df["y_pred"] == 1),
        (err_df["y_true"] == 0) & (err_df["y_pred"] == 0),
        (err_df["y_true"] == 0) & (err_df["y_pred"] == 1),
        (err_df["y_true"] == 1) & (err_df["y_pred"] == 0),
    ]
    labels = ["TP (Correct Purchase)", "TN (Correct No-Purchase)", "FP (False Alarm)", "FN (Missed Purchase)"]
    err_df["outcome_group"] = np.select(conditions, labels, default="Unknown")

    profile = (
        err_df.groupby("outcome_group")
        .agg(
            count=("y_true", "count"),
            pct_pv_zero=("PageValues", lambda s: float((s == 0).mean() * 100)),
            median_pv=("PageValues", "median"),
            median_exit=("ExitRates", "median"),
            median_prod_pages=("ProductRelated", "median"),
            median_prod_dur=("ProductRelated_Duration", "median"),
            pct_nov=("Month", lambda s: float((s == "Nov").mean() * 100)),
            pct_new_visitor=("VisitorType", lambda s: float((s == "New_Visitor").mean() * 100)),
        )
        .reindex(labels)
        .reset_index()
    )

    y_arr = y_test.to_numpy()
    mcnemar_results = {
        "RF_vs_LR": mcnemar_test(
            y_arr,
            detailed_artifacts["Random Forest"]["test_pred"],
            detailed_artifacts["Logistic Regression"]["test_pred"],
        ),
        "RF_vs_SVM": mcnemar_test(
            y_arr,
            detailed_artifacts["Random Forest"]["test_pred"],
            detailed_artifacts["SVM (RBF)"]["test_pred"],
        ),
        "SVM_vs_LR": mcnemar_test(
            y_arr,
            detailed_artifacts["SVM (RBF)"]["test_pred"],
            detailed_artifacts["Logistic Regression"]["test_pred"],
        ),
    }

    return profile, mcnemar_results


def plot_fig09_independent_experiments(
    ablation_df: pd.DataFrame,
    imbalance_df: pd.DataFrame,
    threshold_curves: dict,
    temporal_df: pd.DataFrame,
    full_summary: pd.DataFrame,
) -> None:
    """Figure 9: Results of all three independent experiments beyond standard model comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.2))

    # Panel A: Experiment 1 — PageValues Ablation (F1 & PR-AUC)
    ax = axes[0, 0]
    models = ["Logistic Regression", "SVM (RBF)", "Random Forest"]
    x = np.arange(len(models))
    w = 0.19
    f1_full = [ablation_df[(ablation_df["model"] == m) & (ablation_df["setting"] == "Full Features")]["f1"].iloc[0] for m in models]
    f1_nopv = [ablation_df[(ablation_df["model"] == m) & (ablation_df["setting"] == "Without PageValues")]["f1"].iloc[0] for m in models]
    pr_full = [ablation_df[(ablation_df["model"] == m) & (ablation_df["setting"] == "Full Features")]["pr_auc"].iloc[0] for m in models]
    pr_nopv = [ablation_df[(ablation_df["model"] == m) & (ablation_df["setting"] == "Without PageValues")]["pr_auc"].iloc[0] for m in models]

    b1 = ax.bar(x - 1.5 * w, f1_full, w, label="F1 (Full)", color=PALETTE["navy"])
    b2 = ax.bar(x - 0.5 * w, f1_nopv, w, label="F1 (No PageValues)", color="#93C5FD")
    b3 = ax.bar(x + 0.5 * w, pr_full, w, label="PR-AUC (Full)", color=PALETTE["teal"])
    b4 = ax.bar(x + 1.5 * w, pr_nopv, w, label="PR-AUC (No PageValues)", color="#99F6E4")
    for bars in [b1, b2, b3, b4]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("Held-Out Test Score")
    ax.set_title("(a) Exp 1: PageValues Ablation (Pre-Checkout Prediction)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)

    # Panel B: Experiment 2a — Imbalance Handling Strategies (F1-Score)
    ax = axes[0, 1]
    strategies = ["Unweighted (t=0.50)", "Class Weight Balanced", "SMOTE (Train-Only)", "OOF Threshold Tuned"]
    strat_colors = [PALETTE["slate"], PALETTE["amber"], PALETTE["indigo"], PALETTE["teal"]]
    w = 0.19
    for idx, (strat, col) in enumerate(zip(strategies, strat_colors)):
        vals = [imbalance_df[(imbalance_df["model"] == m) & (imbalance_df["strategy"] == strat)]["f1"].iloc[0] for m in models]
        bars = ax.bar(x + (idx - 1.5) * w, vals, w, label=strat, color=col, alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0.45, 0.80)
    ax.set_ylabel("Held-Out Test F1-Score")
    ax.set_title("(b) Exp 2a: Imbalance & Resampling Strategy Comparison")
    ax.legend(loc="upper left", fontsize=7.8, ncol=2)

    # Panel C: Experiment 2b — Threshold Sensitivity Curve (OOF Val vs Test F1)
    ax = axes[1, 0]
    for m in models:
        tc = threshold_curves[m]
        ax.plot(tc["taus"], tc["test_f1"], linewidth=2.1, color=MODEL_COLORS[m], label=f"{m} (tau*={tc['best_tau']:.2f}, Test F1={tc['test_f1_at_best_tau']:.3f})")
        ax.scatter([tc["best_tau"]], [tc["test_f1_at_best_tau"]], color=MODEL_COLORS[m], s=55, zorder=5)
    ax.axvline(0.50, linestyle="--", color="#475569", linewidth=1.2, label="Default Threshold (0.50)")
    ax.set_xlabel("Decision Threshold (tau)")
    ax.set_ylabel("F1-Score (Held-Out Test)")
    ax.set_xlim(0.05, 0.90)
    ax.set_ylim(0.30, 0.76)
    ax.set_title("(c) Exp 2b: Probability Threshold Optimization (Tuned on Dev OOF)")
    ax.legend(loc="lower left", fontsize=8.0)

    # Panel D: Experiment 3 — Temporal Generalization (Random Split vs Chronological Q4)
    ax = axes[1, 1]
    w = 0.25
    rand_f1 = [full_summary.loc[full_summary["model"] == m, "test_f1"].iloc[0] for m in models]
    q4_f1 = [temporal_df.loc[temporal_df["model"] == m, "f1"].iloc[0] for m in models]
    q4_pr = [temporal_df.loc[temporal_df["model"] == m, "pr_auc"].iloc[0] for m in models]
    b1 = ax.bar(x - w, rand_f1, w, label="Random Split Test F1", color=PALETTE["navy"])
    b2 = ax.bar(x, q4_f1, w, label="Temporal Q4 Test F1", color=PALETTE["amber"])
    b3 = ax.bar(x + w, q4_pr, w, label="Temporal Q4 PR-AUC", color=PALETTE["teal"])
    for bars in [b1, b2, b3]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 0.88)
    ax.set_ylabel("Score")
    ax.set_title("(d) Exp 3: Temporal Shift (Train Feb-Sep -> Test Oct-Dec Q4)")
    ax.legend(loc="upper left", fontsize=8.2)

    fig.suptitle(
        "Independent Experiments Beyond Standard Model Comparison",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig09_independent_experiments.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig10_error_and_calibration(
    detailed_artifacts: dict,
    y_test: pd.Series,
    error_profile: pd.DataFrame,
) -> None:
    """Figure 10: Probability calibration curves and Random Forest FP/FN behavioral profile."""
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: Calibration Curve
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color="#475569", linewidth=1.3, label="Perfect Calibration")
    for name in ["Logistic Regression", "SVM (RBF)", "Random Forest"]:
        prob = detailed_artifacts[name]["test_prob"]
        brier = detailed_artifacts[name]["test_metrics"]["brier"]
        frac_pos, mean_pred = calibration_curve(y_test, prob, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "-o", linewidth=2.0, markersize=5.5, color=MODEL_COLORS[name], label=f"{name} (Brier={brier:.3f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction of Purchases")
    ax.set_title("(a) Probability Calibration (Decile Reliability Diagram)")
    ax.legend(loc="upper left", fontsize=8.5)

    # Panel B: Error Analysis profile across TP, TN, FP, FN
    ax = axes[1]
    groups = error_profile["outcome_group"].tolist()
    short_labels = [
        f"TP\n(n={int(error_profile.loc[0, 'count'])})",
        f"TN\n(n={int(error_profile.loc[1, 'count'])})",
        f"FP\n(n={int(error_profile.loc[2, 'count'])})",
        f"FN\n(n={int(error_profile.loc[3, 'count'])})",
    ]
    x = np.arange(len(groups))
    w = 0.34
    pv_zero = error_profile["pct_pv_zero"].values
    nov_pct = error_profile["pct_nov"].values

    b1 = ax.bar(x - w / 2, pv_zero, w, color=PALETTE["crimson"], alpha=0.88, label="% with PageValues == 0")
    b2 = ax.bar(x + w / 2, nov_pct, w, color=PALETTE["amber"], alpha=0.88, label="% in November (Peak)")
    for bars in [b1, b2]:
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Share Within Outcome Group (%)")
    ax.set_title("(b) Random Forest Error Anatomy: Why False Negatives & False Positives Occur")
    ax.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig10_error_and_calibration.png", bbox_inches="tight")
    plt.close(fig)


def run_all_experiments() -> dict:
    """Run all 3 independent experiments and held-out error analysis."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})

    artifacts = joblib.load(RESULTS_DIR / "trained_artifacts.joblib")
    with open(RESULTS_DIR / "modeling_summary.json") as f:
        mod_summary = json.load(f)

    X_dev = artifacts["X_dev"]
    X_test = artifacts["X_test"]
    y_dev = artifacts["y_dev"]
    y_test = artifacts["y_test"]
    detailed_artifacts = artifacts["detailed_artifacts"]
    full_summary = pd.DataFrame(mod_summary["model_comparison"])
    tuning_logs = mod_summary["tuning_logs"]
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    ablation_df, rf_nopv_perm = experiment_pagevalues_ablation(
        X_dev, y_dev, X_test, y_test, full_summary, tuning_logs
    )
    imbalance_df, threshold_curves = experiment_imbalance_and_threshold(
        X_dev, y_dev, X_test, y_test, cv, tuning_logs
    )
    temporal_df = experiment_temporal_generalization(tuning_logs)
    error_profile, mcnemar_results = analyze_errors(X_test, y_test, detailed_artifacts)

    plot_fig09_independent_experiments(
        ablation_df, imbalance_df, threshold_curves, temporal_df, full_summary
    )
    plot_fig10_error_and_calibration(detailed_artifacts, y_test, error_profile)

    ablation_df.to_csv(RESULTS_DIR / "exp1_pagevalues_ablation.csv", index=False)
    rf_nopv_perm.to_csv(RESULTS_DIR / "exp1_rf_nopv_permutation.csv", index=False)
    imbalance_df.to_csv(RESULTS_DIR / "exp2_imbalance_threshold.csv", index=False)
    temporal_df.to_csv(RESULTS_DIR / "exp3_temporal_generalization.csv", index=False)
    error_profile.to_csv(RESULTS_DIR / "error_profile.csv", index=False)

    summary = {
        "ablation": ablation_df.to_dict(orient="records"),
        "imbalance": imbalance_df.to_dict(orient="records"),
        "temporal": temporal_df.to_dict(orient="records"),
        "error_profile": error_profile.to_dict(orient="records"),
        "mcnemar": mcnemar_results,
    }
    with open(RESULTS_DIR / "experiments_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = run_all_experiments()
    print("=== Experiment 1: PageValues Ablation ===")
    print(pd.DataFrame(res["ablation"]).round(4).to_string(index=False))
    print("\n=== Experiment 2: Imbalance & Threshold ===")
    print(pd.DataFrame(res["imbalance"])[["model", "strategy", "threshold", "precision", "recall", "f1", "pr_auc"]].round(4).to_string(index=False))
    print("\n=== Experiment 3: Temporal Generalization ===")
    print(pd.DataFrame(res["temporal"])[["model", "precision", "recall", "f1", "roc_auc", "pr_auc"]].round(4).to_string(index=False))
    print("\n=== Error Profile ===")
    print(pd.DataFrame(res["error_profile"]).round(2).to_string(index=False))
    print("\n=== McNemar Tests ===")
    print(json.dumps(res["mcnemar"], indent=2))
