"""Model development, 5-fold stratified CV hyperparameter tuning, and held-out test evaluation."""

from __future__ import annotations

import json
import time
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.config import CV_SPLITS, FIGURES_DIR, MODEL_COLORS, PALETTE, RANDOM_STATE, RESULTS_DIR
from src.preprocessing import build_preprocessor, prepare_dataset


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute comprehensive binary classification metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    if y_prob is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
        metrics["brier"] = float(brier_score_loss(y_true, y_prob))
    return metrics


def sweep_hyperparameter_curves(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    cv: StratifiedKFold,
) -> Dict[str, pd.DataFrame]:
    """Generate training vs CV validation curves for key hyperparameters."""
    curves: Dict[str, pd.DataFrame] = {}

    # 1. Logistic Regression C sweep
    lr_rows = []
    for c_val in [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]:
        pipe = Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        C=c_val, class_weight="balanced", max_iter=3000, random_state=RANDOM_STATE
                    ),
                ),
            ]
        )
        res = cross_validate(
            pipe,
            X_dev,
            y_dev,
            cv=cv,
            scoring=["f1", "average_precision", "roc_auc"],
            return_train_score=True,
            n_jobs=-1,
        )
        lr_rows.append(
            {
                "param_value": c_val,
                "train_f1": float(res["train_f1"].mean()),
                "val_f1": float(res["test_f1"].mean()),
                "val_f1_std": float(res["test_f1"].std()),
                "train_pr_auc": float(res["train_average_precision"].mean()),
                "val_pr_auc": float(res["test_average_precision"].mean()),
            }
        )
    curves["lr_C"] = pd.DataFrame(lr_rows)

    # 2. SVM RBF C sweep (gamma='scale')
    svm_c_rows = []
    for c_val in [0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0]:
        pipe = Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    SVC(
                        C=c_val,
                        kernel="rbf",
                        gamma="scale",
                        class_weight="balanced",
                        cache_size=500,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        res = cross_validate(
            pipe,
            X_dev,
            y_dev,
            cv=cv,
            scoring=["f1", "average_precision", "roc_auc"],
            return_train_score=True,
            n_jobs=-1,
        )
        svm_c_rows.append(
            {
                "param_value": c_val,
                "train_f1": float(res["train_f1"].mean()),
                "val_f1": float(res["test_f1"].mean()),
                "val_f1_std": float(res["test_f1"].std()),
                "train_pr_auc": float(res["train_average_precision"].mean()),
                "val_pr_auc": float(res["test_average_precision"].mean()),
            }
        )
    curves["svm_C"] = pd.DataFrame(svm_c_rows)

    # 3. SVM RBF gamma sweep (C=1.0)
    svm_g_rows = []
    for g_val in [0.001, 0.005, 0.01, 0.03, 0.05, 0.1, 0.3, 1.0]:
        pipe = Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    SVC(
                        C=1.0,
                        kernel="rbf",
                        gamma=g_val,
                        class_weight="balanced",
                        cache_size=500,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )
        res = cross_validate(
            pipe,
            X_dev,
            y_dev,
            cv=cv,
            scoring=["f1", "average_precision", "roc_auc"],
            return_train_score=True,
            n_jobs=-1,
        )
        svm_g_rows.append(
            {
                "param_value": g_val,
                "train_f1": float(res["train_f1"].mean()),
                "val_f1": float(res["test_f1"].mean()),
                "val_f1_std": float(res["test_f1"].std()),
                "train_pr_auc": float(res["train_average_precision"].mean()),
                "val_pr_auc": float(res["test_average_precision"].mean()),
            }
        )
    curves["svm_gamma"] = pd.DataFrame(svm_g_rows)

    # 4. Random Forest max_depth sweep
    rf_depth_rows = []
    depth_values = [3, 5, 7, 9, 11, 14, 18, 24, 32]
    for d in depth_values:
        pipe = Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=d,
                        min_samples_leaf=3,
                        class_weight="balanced_subsample",
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        )
        res = cross_validate(
            pipe,
            X_dev,
            y_dev,
            cv=cv,
            scoring=["f1", "average_precision", "roc_auc"],
            return_train_score=True,
            n_jobs=-1,
        )
        rf_depth_rows.append(
            {
                "param_value": d,
                "train_f1": float(res["train_f1"].mean()),
                "val_f1": float(res["test_f1"].mean()),
                "val_f1_std": float(res["test_f1"].std()),
                "train_pr_auc": float(res["train_average_precision"].mean()),
                "val_pr_auc": float(res["test_average_precision"].mean()),
            }
        )
    curves["rf_max_depth"] = pd.DataFrame(rf_depth_rows)

    return curves


def tune_models(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    cv: StratifiedKFold,
) -> Tuple[Dict[str, Pipeline], Dict[str, dict]]:
    """Run 5-fold stratified GridSearchCV for LR, SVM, and Random Forest."""
    tuning_logs: Dict[str, dict] = {}
    tuned_pipelines: Dict[str, Pipeline] = {}

    # Baseline: DummyClassifier (Majority class)
    tuned_pipelines["Dummy (Majority)"] = Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=False)),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]
    )

    # 1. Logistic Regression
    lr_pipe = Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)),
        ]
    )
    lr_grid = {
        "clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    }
    lr_search = GridSearchCV(
        lr_pipe,
        lr_grid,
        cv=cv,
        scoring={"f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"},
        refit="f1",
        n_jobs=-1,
    )
    lr_search.fit(X_dev, y_dev)
    tuned_pipelines["Logistic Regression"] = lr_search.best_estimator_
    tuning_logs["Logistic Regression"] = {
        "best_params": lr_search.best_params_,
        "best_cv_f1": float(lr_search.best_score_),
        "n_candidates": len(lr_search.cv_results_["params"]),
    }

    # 2. SVM (Grid search over kernel, C, gamma, class_weight, then Platt calibration)
    svm_pipe = Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=True)),
            ("clf", SVC(cache_size=500, random_state=RANDOM_STATE)),
        ]
    )
    svm_grid = [
        {
            "clf__kernel": ["rbf"],
            "clf__C": [0.5, 1.0, 2.0, 5.0],
            "clf__gamma": ["scale", 0.01, 0.05],
            "clf__class_weight": [None, "balanced"],
        },
        {
            "clf__kernel": ["linear"],
            "clf__C": [0.1, 1.0],
            "clf__class_weight": [None, "balanced"],
        },
    ]
    svm_search = GridSearchCV(
        svm_pipe,
        svm_grid,
        cv=cv,
        scoring={"f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"},
        refit="f1",
        n_jobs=-1,
    )
    svm_search.fit(X_dev, y_dev)
    best_svc_params = {
        k.replace("clf__", ""): v for k, v in svm_search.best_params_.items()
    }
    best_svc = SVC(**best_svc_params, cache_size=500, random_state=RANDOM_STATE)
    # Calibrate SVM probabilities via internal 3-fold Platt scaling (zero FutureWarning)
    calibrated_svm = CalibratedClassifierCV(best_svc, cv=3, method="sigmoid", ensemble=False)
    tuned_pipelines["SVM (RBF)"] = Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=True)),
            ("clf", calibrated_svm),
        ]
    )
    tuning_logs["SVM (RBF)"] = {
        "best_params": svm_search.best_params_,
        "best_cv_f1": float(svm_search.best_score_),
        "n_candidates": len(svm_search.cv_results_["params"]),
    }

    # 3. Random Forest (n_jobs=1 inside GridSearchCV to avoid nested loky oversubscription)
    rf_pipe = Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=False)),
            ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
        ]
    )
    rf_grid = {
        "clf__n_estimators": [200],
        "clf__max_depth": [8, 12, 16, None],
        "clf__min_samples_leaf": [1, 3, 5],
        "clf__max_features": ["sqrt", 0.35],
        "clf__class_weight": [None, "balanced_subsample"],
    }
    rf_search = GridSearchCV(
        rf_pipe,
        rf_grid,
        cv=cv,
        scoring={"f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"},
        refit="f1",
        n_jobs=-1,
    )
    rf_search.fit(X_dev, y_dev)
    best_rf_params = {k.replace("clf__", ""): v for k, v in rf_search.best_params_.items()}
    best_rf_params["n_estimators"] = 350
    final_rf_logged_params = dict(rf_search.best_params_)
    final_rf_logged_params["clf__n_estimators"] = 350
    tuned_pipelines["Random Forest"] = Pipeline(
        [
            ("prep", build_preprocessor(scale_numeric=False)),
            ("clf", RandomForestClassifier(**best_rf_params, random_state=RANDOM_STATE, n_jobs=1)),
        ]
    )
    tuning_logs["Random Forest"] = {
        "best_params": final_rf_logged_params,
        "best_cv_f1": float(rf_search.best_score_),
        "grid_n_estimators": 200,
        "n_candidates": len(rf_search.cv_results_["params"]),
    }

    return tuned_pipelines, tuning_logs


def evaluate_models(
    tuned_pipelines: Dict[str, Pipeline],
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: StratifiedKFold,
) -> Tuple[List[dict], Dict[str, dict], Dict[str, Pipeline]]:
    """Evaluate CV validation performance and single held-out test evaluation."""
    summary_rows: List[dict] = []
    detailed_artifacts: Dict[str, dict] = {}
    fitted_models: Dict[str, Pipeline] = {}

    for name, pipe in tuned_pipelines.items():
        # 1. Single-pass 5-fold stratified CV collecting per-fold metrics & OOF probs
        oof_probs = np.zeros(len(X_dev), dtype=float)
        fold_metrics: List[Dict[str, float]] = []
        for tr_idx, va_idx in cv.split(X_dev, y_dev):
            fold_pipe = clone(pipe)
            fold_pipe.fit(X_dev.iloc[tr_idx], y_dev.iloc[tr_idx])
            va_prob = fold_pipe.predict_proba(X_dev.iloc[va_idx])[:, 1]
            va_pred = fold_pipe.predict(X_dev.iloc[va_idx])
            oof_probs[va_idx] = va_prob
            fold_metrics.append(compute_classification_metrics(y_dev.iloc[va_idx], va_pred, va_prob))

        fm_df = pd.DataFrame(fold_metrics)

        # 2. Fit on full dev set & evaluate once on held-out test set
        final_pipe = clone(pipe)
        t0 = time.perf_counter()
        final_pipe.fit(X_dev, y_dev)
        fit_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        test_prob = final_pipe.predict_proba(X_test)[:, 1]
        test_pred = final_pipe.predict(X_test)
        infer_time_ms = (time.perf_counter() - t1) * 1000.0

        test_metrics = compute_classification_metrics(y_test, test_pred, test_prob)

        row = {
            "model": name,
            "cv_accuracy_mean": float(fm_df["accuracy"].mean()),
            "cv_accuracy_std": float(fm_df["accuracy"].std(ddof=0)),
            "cv_precision_mean": float(fm_df["precision"].mean()),
            "cv_recall_mean": float(fm_df["recall"].mean()),
            "cv_f1_mean": float(fm_df["f1"].mean()),
            "cv_f1_std": float(fm_df["f1"].std(ddof=0)),
            "cv_roc_auc_mean": float(fm_df["roc_auc"].mean()),
            "cv_pr_auc_mean": float(fm_df["pr_auc"].mean()),
            "fit_time_s": float(fit_time),
            "infer_time_ms": float(infer_time_ms),
            **{f"test_{k}": v for k, v in test_metrics.items()},
        }
        summary_rows.append(row)
        fitted_models[name] = final_pipe
        detailed_artifacts[name] = {
            "oof_prob": oof_probs,
            "test_prob": test_prob,
            "test_pred": test_pred,
            "test_metrics": test_metrics,
        }

    return summary_rows, detailed_artifacts, fitted_models


def compute_feature_importances(
    fitted_models: Dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, pd.DataFrame]:
    """Extract LR standardized coefficients, RF Gini importances, and Permutation Importance on held-out test."""
    results: Dict[str, pd.DataFrame] = {}

    # 1. Logistic Regression standardized coefficients
    lr_pipe = fitted_models["Logistic Regression"]
    lr_names = lr_pipe.named_steps["prep"].get_feature_names_out()
    lr_coefs = lr_pipe.named_steps["clf"].coef_[0]
    results["lr_coefficients"] = (
        pd.DataFrame({"feature": lr_names, "coef": lr_coefs, "abs_coef": np.abs(lr_coefs)})
        .sort_values("abs_coef", ascending=False)
        .reset_index(drop=True)
    )

    # 2. Random Forest MDI (Gini) feature importances
    rf_pipe = fitted_models["Random Forest"]
    rf_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    rf_imp = rf_pipe.named_steps["clf"].feature_importances_
    results["rf_mdi"] = (
        pd.DataFrame({"feature": rf_names, "importance": rf_imp})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # 3. Permutation Importance across all 3 learned models on held-out test set
    for name in ["Logistic Regression", "SVM (RBF)", "Random Forest"]:
        repeats = 5 if "SVM" in name else 10
        perm = permutation_importance(
            fitted_models[name],
            X_test,
            y_test,
            scoring="average_precision",
            n_repeats=repeats,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        results[f"perm_{name}"] = (
            pd.DataFrame(
                {
                    "feature": X_test.columns,
                    "importance_mean": perm.importances_mean,
                    "importance_std": perm.importances_std,
                }
            )
            .sort_values("importance_mean", ascending=False)
            .reset_index(drop=True)
        )

    return results


def plot_fig05_hyperparameter_curves(curves: Dict[str, pd.DataFrame]) -> None:
    """Figure 5: Train vs 5-Fold CV validation curves across model hyperparameters."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.8))

    specs = [
        ("lr_C", "(a) Logistic Regression: Regularization Strength C", "C (log scale)", True),
        ("svm_C", "(b) SVM (RBF): Margin Penalty C (gamma='scale')", "C (log scale)", True),
        ("svm_gamma", "(c) SVM (RBF): Kernel Width gamma (C=1.0)", "gamma (log scale)", True),
        ("rf_max_depth", "(d) Random Forest: Tree max_depth (n_estimators=250)", "max_depth", False),
    ]

    for ax, (key, title, xlabel, log_x) in zip(axes.ravel(), specs):
        df_c = curves[key]
        x = df_c["param_value"]
        ax.plot(x, df_c["train_f1"], "--o", color=PALETTE["slate"], linewidth=1.6, markersize=5, label="Train F1")
        ax.plot(x, df_c["val_f1"], "-s", color=PALETTE["teal"], linewidth=2.2, markersize=6, label="CV Val F1")
        ax.fill_between(
            x,
            df_c["val_f1"] - df_c["val_f1_std"],
            df_c["val_f1"] + df_c["val_f1_std"],
            color=PALETTE["teal"],
            alpha=0.14,
        )
        ax.plot(x, df_c["val_pr_auc"], "-^", color=PALETTE["amber"], linewidth=1.9, markersize=5.5, label="CV Val PR-AUC")

        best_idx = df_c["val_f1"].idxmax()
        best_x = df_c.loc[best_idx, "param_value"]
        best_y = df_c.loc[best_idx, "val_f1"]
        ax.scatter([best_x], [best_y], color=PALETTE["crimson"], s=90, zorder=5, label=f"Best F1 ({best_x}: {best_y:.3f})")

        if log_x:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Score")
        ax.set_ylim(0.55, 1.02)
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Hyperparameter Sensitivity & Bias-Variance Trade-off (5-Fold Stratified CV)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig05_hyperparameter_tuning.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig06_model_comparison(
    summary_df: pd.DataFrame,
    detailed_artifacts: Dict[str, dict],
    y_test: pd.Series,
) -> None:
    """Figure 6: Held-out test ROC curves, Precision-Recall curves, and metric comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})

    # Panel A: ROC Curve
    ax = axes[0]
    for name in ["Logistic Regression", "SVM (RBF)", "Random Forest", "Dummy (Majority)"]:
        prob = detailed_artifacts[name]["test_prob"]
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = detailed_artifacts[name]["test_metrics"]["roc_auc"]
        ls = "--" if "Dummy" in name else "-"
        lw = 1.4 if "Dummy" in name else 2.2
        ax.plot(fpr, tpr, linestyle=ls, linewidth=lw, color=MODEL_COLORS[name], label=f"{name} (AUC={auc:.3f})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("(a) ROC Curves (Held-Out Test Set)")
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel B: Precision-Recall Curve
    ax = axes[1]
    prevalence = float(y_test.mean())
    for name in ["Logistic Regression", "SVM (RBF)", "Random Forest"]:
        prob = detailed_artifacts[name]["test_prob"]
        prec, rec, _ = precision_recall_curve(y_test, prob)
        pr_auc = detailed_artifacts[name]["test_metrics"]["pr_auc"]
        ax.plot(rec, prec, linewidth=2.2, color=MODEL_COLORS[name], label=f"{name} (AP={pr_auc:.3f})")
    ax.axhline(prevalence, linestyle="--", color=MODEL_COLORS["Dummy (Majority)"], linewidth=1.4, label=f"No-Skill Baseline ({prevalence:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("(b) Precision-Recall Curves (Held-Out Test)")
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel C: Grouped bar chart of key test metrics
    ax = axes[2]
    metrics_to_plot = ["test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc"]
    metric_labels = ["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    models_order = ["Dummy (Majority)", "Logistic Regression", "SVM (RBF)", "Random Forest"]
    x = np.arange(len(metric_labels))
    width = 0.19

    for idx, m_name in enumerate(models_order):
        row = summary_df.loc[summary_df["model"] == m_name].iloc[0]
        vals = [row[m] for m in metrics_to_plot]
        offset = (idx - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=m_name, color=MODEL_COLORS[m_name], alpha=0.92)
        if m_name != "Dummy (Majority)":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.09)
    ax.set_ylabel("Score")
    ax.set_title("(c) Held-Out Test Performance Summary")
    ax.legend(loc="upper left", fontsize=8.2, ncol=2)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig06_model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig07_confusion_matrices(detailed_artifacts: Dict[str, dict], y_test: pd.Series) -> None:
    """Figure 7: Normalized & count confusion matrices on held-out test set."""
    fig, axes = plt.subplots(1, 4, figsize=(15.6, 3.8))
    models_order = ["Dummy (Majority)", "Logistic Regression", "SVM (RBF)", "Random Forest"]

    for ax, name in zip(axes, models_order):
        cm = confusion_matrix(y_test, detailed_artifacts[name]["test_pred"])
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
        annot = np.array(
            [[f"{cm[i, j]:,}\n({cm_norm[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
        )
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            cbar=False,
            xticklabels=["Pred: False", "Pred: True"],
            yticklabels=["True: False", "True: True"] if ax == axes[0] else False,
            annot_kws={"size": 9.5, "fontweight": "bold"},
            ax=ax,
        )
        f1_val = detailed_artifacts[name]["test_metrics"]["f1"]
        ax.set_title(f"{name}\n(Test F1 = {f1_val:.3f})", fontsize=10.5)

    fig.suptitle(
        f"Held-Out Test Confusion Matrices (n = {len(y_test):,}; Row-Normalized %)",
        fontsize=13,
        fontweight="bold",
        y=1.04,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig07_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig08_feature_importance(importances: Dict[str, pd.DataFrame]) -> None:
    """Figure 8: Model explainability — Test permutation importance (RF) & LR directional coefficients."""
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))

    # Panel A: Permutation importance for Random Forest (PR-AUC drop on held-out test)
    ax = axes[0]
    perm_rf = importances["perm_Random Forest"].head(12).iloc[::-1]
    ax.barh(
        perm_rf["feature"],
        perm_rf["importance_mean"],
        xerr=perm_rf["importance_std"],
        color=PALETTE["teal"],
        alpha=0.9,
        capsize=3,
    )
    ax.set_xlabel("Mean Decrease in Test PR-AUC (10 Permutations)")
    ax.set_title("(a) Top 12 Predictors — Random Forest Permutation Importance")

    # Panel B: Top directional standardized coefficients from Logistic Regression
    ax = axes[1]
    lr_df = importances["lr_coefficients"].copy()
    top_pos = lr_df.sort_values("coef", ascending=False).head(6)
    top_neg = lr_df.sort_values("coef", ascending=True).head(6)
    combined = pd.concat([top_pos, top_neg]).sort_values("coef")
    colors = [PALETTE["crimson"] if c < 0 else PALETTE["navy"] for c in combined["coef"]]
    ax.barh(combined["feature"], combined["coef"], color=colors, alpha=0.9)
    ax.axvline(0, color="#334155", linewidth=1.0)
    ax.set_xlabel("Standardized Log-Odds Coefficient (beta)")
    ax.set_title("(b) Logistic Regression Directional Effects (+ Purchase / - No Purchase)")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig08_feature_importance.png", bbox_inches="tight")
    plt.close(fig)


def run_modeling_pipeline() -> Dict:
    """Execute complete tuning, CV validation, held-out test evaluation, and figure generation."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})

    X_dev, X_test, y_dev, y_test, data_meta = prepare_dataset()
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    print("  [models] Sweeping hyperparameter validation curves...", flush=True)
    curves = sweep_hyperparameter_curves(X_dev, y_dev, cv)
    print("  [models] Running 5-fold GridSearchCV across LR, SVM, RF...", flush=True)
    tuned_pipelines, tuning_logs = tune_models(X_dev, y_dev, cv)
    print("  [models] Evaluating CV & held-out test metrics...", flush=True)
    summary_rows, detailed_artifacts, fitted_models = evaluate_models(
        tuned_pipelines, X_dev, y_dev, X_test, y_test, cv
    )
    summary_df = pd.DataFrame(summary_rows)
    print("  [models] Computing permutation & model importances...", flush=True)
    importances = compute_feature_importances(fitted_models, X_test, y_test)

    plot_fig05_hyperparameter_curves(curves)
    plot_fig06_model_comparison(summary_df, detailed_artifacts, y_test)
    plot_fig07_confusion_matrices(detailed_artifacts, y_test)
    plot_fig08_feature_importance(importances)

    # Save structured artifacts for experiments, notebook, report, and slides
    summary_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    for k, df_c in curves.items():
        df_c.to_csv(RESULTS_DIR / f"curve_{k}.csv", index=False)
    for k, df_imp in importances.items():
        df_imp.to_csv(RESULTS_DIR / f"imp_{k}.csv", index=False)

    with open(RESULTS_DIR / "modeling_summary.json", "w") as f:
        json.dump(
            {
                "data_meta": data_meta,
                "tuning_logs": tuning_logs,
                "model_comparison": summary_rows,
            },
            f,
            indent=2,
        )

    joblib.dump(
        {
            "fitted_models": fitted_models,
            "tuned_pipelines": tuned_pipelines,
            "detailed_artifacts": detailed_artifacts,
            "X_dev": X_dev,
            "X_test": X_test,
            "y_dev": y_dev,
            "y_test": y_test,
        },
        RESULTS_DIR / "trained_artifacts.joblib",
    )

    return {
        "data_meta": data_meta,
        "tuning_logs": tuning_logs,
        "summary_df": summary_df,
    }


if __name__ == "__main__":
    out = run_modeling_pipeline()
    cols = ["model", "cv_f1_mean", "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc"]
    print(out["summary_df"][cols].round(4).to_string(index=False))
    print("\nBest hyperparameters:")
    for m, info in out["tuning_logs"].items():
        print(f" - {m}: {info['best_params']} (CV F1={info['best_cv_f1']:.4f})")
