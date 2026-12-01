"""Data loading, cleaning, deterministic feature engineering, and leakage-free preprocessors."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import (
    BOUNDED_NUMERIC_COLS,
    DATA_PATH,
    ENGINEERED_OTHER_COLS,
    ENGINEERED_SKEW_COLS,
    RANDOM_STATE,
    RAW_CATEGORICAL_COLS,
    SKEWED_NUMERIC_COLS,
    TARGET_COL,
    TEST_SIZE,
)


def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw UCI Online Shoppers Purchasing Intention dataset."""
    return pd.read_csv(path)


def engineer_session_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Create row-wise behavioral features and normalize categorical dtypes.

    All derived quantities depend solely on attributes observed within the same
    row, introducing zero cross-sample data leakage.
    """
    df = df_in.copy()

    total_pages = df["Administrative"] + df["Informational"] + df["ProductRelated"]
    total_dur = (
        df["Administrative_Duration"]
        + df["Informational_Duration"]
        + df["ProductRelated_Duration"]
    )

    df["Total_Pages"] = total_pages
    df["Total_Duration"] = total_dur
    df["Avg_Duration_Per_Page"] = total_dur / np.maximum(total_pages, 1)
    df["Product_Page_Share"] = df["ProductRelated"] / np.maximum(total_pages, 1)
    df["Exit_Bounce_Diff"] = df["ExitRates"] - df["BounceRates"]
    df["Has_PageValues"] = (df["PageValues"] > 0).astype(int)

    for col in RAW_CATEGORICAL_COLS:
        df[col] = df[col].astype(str)

    df["Weekend"] = df["Weekend"].astype(int)
    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].astype(int)

    return df


def prepare_dataset(
    path: Path = DATA_PATH,
    drop_duplicates: bool = True,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, dict]:
    """Load, deduplicate, engineer features, and split into stratified dev/test sets."""
    raw_df = load_raw_data(path)
    n_raw = len(raw_df)
    n_duplicates = int(raw_df.duplicated().sum())

    if drop_duplicates:
        clean_df = raw_df.drop_duplicates().reset_index(drop=True)
    else:
        clean_df = raw_df.copy()

    featured_df = engineer_session_features(clean_df)
    X = featured_df.drop(columns=[TARGET_COL])
    y = featured_df[TARGET_COL]

    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    meta = {
        "n_raw": n_raw,
        "n_duplicates_removed": n_duplicates if drop_duplicates else 0,
        "n_clean": len(clean_df),
        "n_dev": len(X_dev),
        "n_test": len(X_test),
        "pos_rate_raw": float(raw_df[TARGET_COL].mean()),
        "pos_rate_clean": float(y.mean()),
        "pos_rate_dev": float(y_dev.mean()),
        "pos_rate_test": float(y_test.mean()),
    }
    return X_dev, X_test, y_dev, y_test, meta


def build_preprocessor(
    scale_numeric: bool = True,
    include_page_values: bool = True,
    include_engineered: bool = True,
    min_frequency: float | None = 0.01,
) -> ColumnTransformer:
    """Construct a leakage-free ColumnTransformer fit strictly on training data.

    Parameters
    ----------
    scale_numeric:
        If True (for Logistic Regression and SVM), applies ``log1p`` to skewed
        non-negative predictors followed by ``StandardScaler`` across all numeric
        features. If False (for Random Forest), passes numeric features through
        unscaled while still one-hot encoding categorical codes.
    include_page_values:
        If False, removes ``PageValues`` and ``Has_PageValues`` for the
        pre-checkout ablation experiment.
    include_engineered:
        If False, restricts numeric inputs to the original 10 numeric predictors
        plus ``Weekend``.
    min_frequency:
        Minimum category proportion for ``OneHotEncoder``; infrequent nominal
        codes (<1%) are pooled into a single infrequent category to reduce
        high-dimensional sparsity.
    """
    skew_cols = list(SKEWED_NUMERIC_COLS)
    other_cols = list(BOUNDED_NUMERIC_COLS) + ["Weekend"]

    if include_engineered:
        skew_cols += list(ENGINEERED_SKEW_COLS)
        other_cols += list(ENGINEERED_OTHER_COLS)

    if not include_page_values:
        skew_cols = [c for c in skew_cols if c != "PageValues"]
        other_cols = [c for c in other_cols if c != "Has_PageValues"]

    cat_encoder = OneHotEncoder(
        handle_unknown="infrequent_if_exist" if min_frequency is not None else "ignore",
        min_frequency=min_frequency,
        sparse_output=False,
    )

    if scale_numeric:
        skew_pipe = Pipeline(
            [
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers = [
            ("skew_num", skew_pipe, skew_cols),
            ("other_num", StandardScaler(), other_cols),
            ("cat", cat_encoder, list(RAW_CATEGORICAL_COLS)),
        ]
    else:
        transformers = [
            ("num", "passthrough", skew_cols + other_cols),
            ("cat", cat_encoder, list(RAW_CATEGORICAL_COLS)),
        ]

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
