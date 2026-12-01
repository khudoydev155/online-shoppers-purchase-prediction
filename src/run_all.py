"""End-to-end reproducibility runner for EDA, modeling, and independent experiments."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

import time

from src.eda import run_eda
from src.experiments import run_all_experiments
from src.models import run_modeling_pipeline


def main() -> None:
    t0 = time.perf_counter()
    print("[1/3] Running Exploratory Data Analysis & generating Figures 1-4...")
    eda_stats = run_eda()
    print(f"      Done ({eda_stats['n_raw']} raw -> {eda_stats['n_clean']} unique sessions).")

    print("[2/3] Running Model Tuning, Validation Curves & Held-Out Evaluation (Figures 5-8)...")
    mod_out = run_modeling_pipeline()
    print("      Done. Held-out test summary:")
    cols = ["model", "cv_f1_mean", "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc"]
    print(mod_out["summary_df"][cols].round(4).to_string(index=False))

    print("[3/3] Running Independent Experiments & Error Analysis (Figures 9-10)...")
    exp_out = run_all_experiments()
    print(f"      Done in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
