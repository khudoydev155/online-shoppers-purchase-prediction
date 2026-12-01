"""Exploratory Data Analysis: statistical tests, summaries, and 4 publication-grade figures."""

from __future__ import annotations

import json
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import (
    FIGURES_DIR,
    MONTH_ORDER,
    PALETTE,
    RAW_CATEGORICAL_COLS,
    RAW_NUMERIC_COLS,
    RESULTS_DIR,
    TARGET_COL,
)
from src.preprocessing import load_raw_data


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def wilson_ci(k: np.ndarray | pd.Series, n: np.ndarray | pd.Series, z: float = 1.96) -> Tuple[np.ndarray, np.ndarray]:
    """Compute 95% Wilson score confidence intervals for conversion proportions."""
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return center - half, center + half


def cramers_v(contingency: pd.DataFrame) -> float:
    """Compute bias-corrected Cramér's V effect size for contingency tables."""
    chi2 = stats.chi2_contingency(contingency)[0]
    n = contingency.to_numpy().sum()
    r, k = contingency.shape
    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)
    denom = min((k_corr - 1), (r_corr - 1))
    return float(np.sqrt(phi2_corr / denom)) if denom > 0 else 0.0


def compute_eda_statistics(df_raw: pd.DataFrame) -> Dict:
    """Compute statistical summaries and hypothesis tests across all features."""
    df_clean = df_raw.drop_duplicates().reset_index(drop=True)
    y_raw = df_raw[TARGET_COL].astype(int)
    y_clean = df_clean[TARGET_COL].astype(int)

    num_stats = []
    for col in RAW_NUMERIC_COLS:
        g0 = df_clean.loc[y_clean == 0, col]
        g1 = df_clean.loc[y_clean == 1, col]
        u_stat, p_val = stats.mannwhitneyu(g0, g1, alternative="two-sided")
        r_spear, _ = stats.spearmanr(df_clean[col], y_clean)
        r_pear, _ = stats.pearsonr(df_clean[col], y_clean)
        num_stats.append(
            {
                "feature": col,
                "min": float(df_clean[col].min()),
                "median": float(df_clean[col].median()),
                "mean": float(df_clean[col].mean()),
                "std": float(df_clean[col].std()),
                "max": float(df_clean[col].max()),
                "zero_pct": float((df_clean[col] == 0).mean() * 100),
                "skew": float(df_clean[col].skew()),
                "mean_no_purchase": float(g0.mean()),
                "mean_purchase": float(g1.mean()),
                "median_no_purchase": float(g0.median()),
                "median_purchase": float(g1.median()),
                "spearman_r": float(r_spear),
                "pearson_r": float(r_pear),
                "mannwhitney_u": float(u_stat),
                "p_value": float(p_val),
            }
        )

    cat_stats = []
    for col in RAW_CATEGORICAL_COLS + ["Weekend"]:
        ct = pd.crosstab(df_clean[col], y_clean)
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        cat_stats.append(
            {
                "feature": col,
                "n_levels": int(df_clean[col].nunique()),
                "chi2": float(chi2),
                "dof": int(dof),
                "p_value": float(p_val),
                "cramers_v": cramers_v(ct),
            }
        )

    pv0_rate = float(df_clean.loc[df_clean["PageValues"] == 0, TARGET_COL].mean())
    pvpos_rate = float(df_clean.loc[df_clean["PageValues"] > 0, TARGET_COL].mean())
    pvpos_share_of_purchases = float(
        df_clean.loc[df_clean[TARGET_COL], "PageValues"].gt(0).mean()
    )

    summary = {
        "n_raw": int(len(df_raw)),
        "n_columns": int(df_raw.shape[1]),
        "n_missing": int(df_raw.isna().sum().sum()),
        "n_exact_duplicates": int(df_raw.duplicated().sum()),
        "n_clean": int(len(df_clean)),
        "raw_class_counts": {str(k): int(v) for k, v in y_raw.value_counts().items()},
        "raw_positive_rate": float(y_raw.mean()),
        "clean_class_counts": {str(k): int(v) for k, v in y_clean.value_counts().items()},
        "clean_positive_rate": float(y_clean.mean()),
        "bounce_gt_exit_count": int((df_clean["BounceRates"] > df_clean["ExitRates"]).sum()),
        "pagevalues_zero_pct": float((df_clean["PageValues"] == 0).mean() * 100),
        "pagevalues_zero_conv_rate": pv0_rate,
        "pagevalues_pos_conv_rate": pvpos_rate,
        "pagevalues_pos_share_of_purchases": pvpos_share_of_purchases,
        "numeric_stats": num_stats,
        "categorical_stats": cat_stats,
        "monthly_conversion": (
            df_clean.groupby("Month")[TARGET_COL]
            .agg(["count", "sum", "mean"])
            .reindex(MONTH_ORDER)
            .reset_index()
            .to_dict(orient="records")
        ),
        "visitor_conversion": (
            df_clean.groupby("VisitorType")[TARGET_COL]
            .agg(["count", "sum", "mean"])
            .reset_index()
            .to_dict(orient="records")
        ),
    }
    return summary


def plot_fig01_target_and_temporal(df: pd.DataFrame) -> None:
    """Figure 1: Class imbalance, monthly conversion dynamics, and visitor/weekend rates."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), gridspec_kw={"width_ratios": [0.85, 1.45, 1.05]})

    # Panel A: Target distribution
    ax = axes[0]
    counts = df[TARGET_COL].value_counts().sort_index()
    labels = ["No Purchase\n(False)", "Purchase\n(True)"]
    colors = [PALETTE["neg"], PALETTE["pos"]]
    bars = ax.bar(labels, counts.values, color=colors, width=0.55, edgecolor="white", linewidth=1.2)
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 180,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Number of Sessions")
    ax.set_title("(a) Target Distribution (Imbalance 5.4:1)")

    # Panel B: Monthly sessions + conversion rate
    ax = axes[1]
    m_df = df.groupby("Month")[TARGET_COL].agg(["count", "sum", "mean"]).reindex(MONTH_ORDER)
    x = np.arange(len(MONTH_ORDER))
    ax.bar(x, m_df["count"], color=PALETTE["light_gray"], edgecolor="#CBD5E1", label="Total Sessions")
    ax.set_xticks(x)
    ax.set_xticklabels(MONTH_ORDER)
    ax.set_ylabel("Session Volume", color="#475569")
    ax.set_ylim(0, m_df["count"].max() * 1.18)
    ax.set_title("(b) Monthly Volume & Conversion Rate (Jan/Apr Absent)")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    conv_pct = m_df["mean"] * 100
    ax2.plot(x, conv_pct, color=PALETTE["crimson"], marker="o", linewidth=2.2, markersize=6, label="Purchase Rate (%)")
    for xi, yi in zip(x, conv_pct):
        offset = 1.4 if xi != 8 else 1.5
        ax2.text(xi, yi + offset, f"{yi:.1f}%", ha="center", va="bottom", fontsize=8.5, color=PALETTE["crimson"], fontweight="bold")
    ax2.set_ylabel("Purchase Rate (%)", color=PALETTE["crimson"])
    ax2.set_ylim(0, 31)
    ax2.grid(False)

    # Combined legend
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.9)

    # Panel C: VisitorType & Weekend conversion rates with 95% Wilson CI
    ax = axes[2]
    groups = []
    for name, grp in [
        ("New Visitor", df[df["VisitorType"] == "New_Visitor"]),
        ("Other Visitor", df[df["VisitorType"] == "Other"]),
        ("Returning Visitor", df[df["VisitorType"] == "Returning_Visitor"]),
        ("Weekend = True", df[df["Weekend"] == True]),
        ("Weekend = False", df[df["Weekend"] == False]),
    ]:
        n = len(grp)
        k = int(grp[TARGET_COL].sum())
        lo, hi = wilson_ci(np.array([k]), np.array([n]))
        groups.append((name, k / n * 100, (k / n - lo[0]) * 100, (hi[0] - k / n) * 100, n))

    gdf = pd.DataFrame(groups, columns=["Group", "Rate", "ErrLow", "ErrHigh", "N"])
    y_pos = np.arange(len(gdf))
    bar_colors = [PALETTE["teal"], PALETTE["slate"], PALETTE["navy"], PALETTE["amber"], PALETTE["slate"]]
    ax.barh(y_pos, gdf["Rate"], xerr=[gdf["ErrLow"], gdf["ErrHigh"]], color=bar_colors, height=0.58, capsize=3, alpha=0.92)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(gdf["Group"])
    ax.invert_yaxis()
    for yp, row in gdf.iterrows():
        ax.text(
            row["Rate"] + row["ErrHigh"] + 0.8,
            yp,
            f"{row['Rate']:.1f}% (n={int(row['N']):,})",
            va="center",
            fontsize=8.8,
        )
    ax.set_xlim(0, 38)
    ax.set_xlabel("Purchase Rate (%) ± 95% Wilson CI")
    ax.set_title("(c) Visitor Type & Weekend Conversion")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig01_eda_target_temporal.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig02_behavioral_distributions(df: pd.DataFrame) -> None:
    """Figure 2: Conditional distributions of top 6 numerical predictors by Revenue."""
    features = [
        ("PageValues", "log1p(PageValues)", True),
        ("ExitRates", "ExitRates (proportion)", False),
        ("BounceRates", "BounceRates (proportion)", False),
        ("ProductRelated", "log1p(ProductRelated pages)", True),
        ("ProductRelated_Duration", "log1p(ProductRelated Duration s)", True),
        ("Administrative", "log1p(Administrative pages)", True),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2))
    plot_df = df.copy()
    plot_df["Outcome"] = plot_df[TARGET_COL].map({False: "No Purchase", True: "Purchase"})

    for ax, (col, xlabel, use_log) in zip(axes.ravel(), features):
        vals = np.log1p(plot_df[col]) if use_log else plot_df[col]
        tmp = pd.DataFrame({"val": vals, "Outcome": plot_df["Outcome"]})
        sns.violinplot(
            data=tmp,
            x="Outcome",
            y="val",
            hue="Outcome",
            palette={"No Purchase": PALETTE["neg"], "Purchase": PALETTE["pos"]},
            inner="quartile",
            cut=0,
            density_norm="width",
            legend=False,
            ax=ax,
        )
        m0 = tmp.loc[tmp["Outcome"] == "No Purchase", "val"].median()
        m1 = tmp.loc[tmp["Outcome"] == "Purchase", "val"].median()
        ax.set_xlabel("")
        ax.set_ylabel(xlabel)
        ax.set_title(f"{col}  (med: {m0:.2f} vs {m1:.2f})")

    fig.suptitle(
        "Behavioral Feature Distributions by Purchase Outcome (Violin + Quartile Markers)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig02_eda_behavioral_distributions.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig03_correlations_and_ga_space(df: pd.DataFrame) -> None:
    """Figure 3: Spearman correlation heatmap and BounceRates vs ExitRates behavior."""
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Spearman correlation matrix
    ax = axes[0]
    corr_cols = RAW_NUMERIC_COLS + [TARGET_COL]
    corr_df = df[corr_cols].copy()
    corr_df[TARGET_COL] = corr_df[TARGET_COL].astype(int)
    corr_mat = corr_df.corr(method="spearman")
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    short_names = [
        "Admin", "Admin_Dur", "Info", "Info_Dur",
        "ProdRel", "ProdRel_Dur", "Bounce", "Exit",
        "PageVal", "SpecialDay", "Revenue"
    ]
    sns.heatmap(
        corr_mat,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.85,
        vmax=0.85,
        square=True,
        linewidths=0.5,
        xticklabels=short_names,
        yticklabels=short_names,
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("(a) Spearman Rank Correlation Matrix")

    # Panel B: BounceRates vs ExitRates colored by Revenue
    ax = axes[1]
    neg = df[~df[TARGET_COL]]
    pos = df[df[TARGET_COL]]
    ax.scatter(
        neg["ExitRates"],
        neg["BounceRates"],
        s=14,
        alpha=0.28,
        color=PALETTE["neg"],
        label=f"No Purchase (n={len(neg):,})",
        edgecolors="none",
    )
    ax.scatter(
        pos["ExitRates"],
        pos["BounceRates"],
        s=18,
        alpha=0.55,
        color=PALETTE["pos"],
        label=f"Purchase (n={len(pos):,})",
        edgecolors="none",
    )
    ax.plot([0, 0.2], [0, 0.2], linestyle="--", color=PALETTE["crimson"], linewidth=1.3, label="BounceRate = ExitRate")
    ax.set_xlabel("ExitRates")
    ax.set_ylabel("BounceRates")
    ax.set_xlim(-0.005, 0.205)
    ax.set_ylim(-0.005, 0.205)
    ax.set_title("(b) Session Friction Space: ExitRates vs BounceRates")
    ax.legend(loc="upper left", frameon=True, markerscale=1.5)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig03_eda_correlations_ga_space.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig04_categorical_and_pagevalues(df: pd.DataFrame) -> None:
    """Figure 4: Non-monotonic nominal codes, SpecialDay effect, and PageValues regime shift."""
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.0))

    # Panel A: Top 10 TrafficType conversion rates (nominal codes)
    ax = axes[0, 0]
    tt = (
        df.groupby("TrafficType")[TARGET_COL]
        .agg(["count", "sum", "mean"])
        .sort_values("count", ascending=False)
        .head(10)
    )
    x = np.arange(len(tt))
    bars = ax.bar(x, tt["mean"] * 100, color=PALETTE["navy"], alpha=0.88)
    ax.axhline(df[TARGET_COL].mean() * 100, color=PALETTE["crimson"], linestyle="--", linewidth=1.3, label="Overall Mean (15.6%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Code {idx}\n(n={int(c)})" for idx, c in zip(tt.index, tt["count"])], fontsize=8.5)
    ax.set_ylabel("Purchase Rate (%)")
    ax.set_ylim(0, 34)
    for b, r in zip(bars, tt["mean"] * 100):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.7, f"{r:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_title("(a) Top 10 TrafficType Codes (Non-Ordinal Nominal Signal)")
    ax.legend(loc="upper right")

    # Panel B: OperatingSystems conversion rate
    ax = axes[0, 1]
    os_df = df.groupby("OperatingSystems")[TARGET_COL].agg(["count", "sum", "mean"]).sort_values("count", ascending=False).head(6)
    x = np.arange(len(os_df))
    bars = ax.bar(x, os_df["mean"] * 100, color=PALETTE["indigo"], alpha=0.85, zorder=2)
    ax.axhline(df[TARGET_COL].mean() * 100, color=PALETTE["crimson"], linestyle="--", linewidth=1.3, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"OS {idx}\n(n={int(c)})" for idx, c in zip(os_df.index, os_df["count"])], fontsize=8.8)
    ax.set_ylabel("Purchase Rate (%)")
    ax.set_ylim(0, 27)
    for b, r in zip(bars, os_df["mean"] * 100):
        ax.text(
            b.get_x() + b.get_width() / 2,
            r + 0.7,
            f"{r:.1f}%",
            ha="center",
            fontsize=8.8,
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=1.0),
            zorder=3,
        )
    ax.set_title("(b) Top OperatingSystems Codes vs Purchase Rate")

    # Panel C: SpecialDay proximity
    ax = axes[1, 0]
    sd_df = df.groupby("SpecialDay")[TARGET_COL].agg(["count", "sum", "mean"]).sort_index()
    x = np.arange(len(sd_df))
    bars = ax.bar(x, sd_df["mean"] * 100, color=PALETTE["amber"], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{val:.1f}\n(n={int(c):,})" for val, c in zip(sd_df.index, sd_df["count"])], fontsize=8.8)
    ax.set_ylabel("Purchase Rate (%)")
    ax.set_ylim(0, 21)
    for b, r in zip(bars, sd_df["mean"] * 100):
        ax.text(b.get_x() + b.get_width() / 2, r + 0.5, f"{r:.1f}%", ha="center", fontsize=8.8, fontweight="bold")
    ax.set_title("(c) SpecialDay Closeness (Pre-Holiday Window Browsing)")

    # Panel D: PageValues regime discontinuity
    ax = axes[1, 1]
    bins = [-0.01, 0.0, 10.0, 25.0, 50.0, 1000.0]
    bin_labels = ["= 0\n(Zero)", "(0, 10]", "(10, 25]", "(25, 50]", "> 50"]
    pv_bin = pd.cut(df["PageValues"], bins=bins, labels=bin_labels)
    pv_df = df.groupby(pv_bin, observed=False)[TARGET_COL].agg(["count", "sum", "mean"])
    x = np.arange(len(pv_df))
    colors = [PALETTE["slate"], "#2DD4BF", "#14B8A6", PALETTE["teal"], "#115E59"]
    bars = ax.bar(x, pv_df["mean"] * 100, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lbl}\n(n={int(c):,})" for lbl, c in zip(pv_df.index, pv_df["count"])], fontsize=8.8)
    ax.set_ylabel("Purchase Rate (%)")
    ax.set_ylim(0, 93)
    for b, r in zip(bars, pv_df["mean"] * 100):
        ax.text(b.get_x() + b.get_width() / 2, r + 1.8, f"{r:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax.set_title("(d) PageValues Regime Shift (80.6% of Purchases Have PV > 0)")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig04_eda_categorical_and_pagevalues.png", bbox_inches="tight")
    plt.close(fig)


def run_eda() -> Dict:
    """Execute full EDA computation and generate all 4 EDA figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _configure_style()

    df_raw = load_raw_data()
    summary = compute_eda_statistics(df_raw)
    df_clean = df_raw.drop_duplicates().reset_index(drop=True)

    plot_fig01_target_and_temporal(df_clean)
    plot_fig02_behavioral_distributions(df_clean)
    plot_fig03_correlations_and_ga_space(df_clean)
    plot_fig04_categorical_and_pagevalues(df_clean)

    with open(RESULTS_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    stats_out = run_eda()
    print(f"EDA complete: {stats_out['n_raw']} raw -> {stats_out['n_clean']} unique rows.")
    print(f"Positive rate (clean): {stats_out['clean_positive_rate']:.4f}")
    print(f"PageValues==0 conversion: {stats_out['pagevalues_zero_conv_rate']:.4f} vs >0: {stats_out['pagevalues_pos_conv_rate']:.4f}")
