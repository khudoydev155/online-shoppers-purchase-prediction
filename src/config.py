"""Project configuration, paths, constants, and feature definitions."""

import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = (
    PROJECT_ROOT
    / "online+shoppers+purchasing+intention+dataset"
    / "online_shoppers_intention.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
RESULTS_DIR = OUTPUT_DIR / "results"

TARGET_COL = "Revenue"

RAW_NUMERIC_COLS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

RAW_CATEGORICAL_COLS = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
]

RAW_BOOL_COLS = ["Weekend"]

ENGINEERED_SKEW_COLS = [
    "Total_Pages",
    "Total_Duration",
    "Avg_Duration_Per_Page",
]

ENGINEERED_OTHER_COLS = [
    "Product_Page_Share",
    "Exit_Bounce_Diff",
    "Has_PageValues",
]

SKEWED_NUMERIC_COLS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "PageValues",
]

BOUNDED_NUMERIC_COLS = [
    "BounceRates",
    "ExitRates",
    "SpecialDay",
]

MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Academic colorblind-safe palette
PALETTE = {
    "navy": "#1B365D",
    "teal": "#0F766E",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "slate": "#64748B",
    "indigo": "#4338CA",
    "light_gray": "#E2E8F0",
    "bg_gray": "#F8FAFC",
    "neg": "#64748B",
    "pos": "#0F766E",
}

MODEL_COLORS = {
    "Dummy (Majority)": "#94A3B8",
    "Logistic Regression": "#2563EB",
    "SVM (RBF)": "#D97706",
    "Random Forest": "#0F766E",
}
