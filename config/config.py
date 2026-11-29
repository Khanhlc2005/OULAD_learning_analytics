
"""
Central configuration for OULAD Learning Analytics.
All project paths are relative to the repository by default.
"""

import os
from pathlib import Path

# Repository root
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Data directories
# Set OULAD_RAW_DATA_DIR and OULAD_PROCESSED_DATA_DIR
# as environment variables to use custom local directories.
RAW_DATA_DIR = Path(
    os.getenv("OULAD_RAW_DATA_DIR", str(PROJECT_DIR / "data" / "raw"))
)

PROCESSED_DATA_DIR = Path(
    os.getenv(
        "OULAD_PROCESSED_DATA_DIR",
        str(PROJECT_DIR / "data" / "processed")
    )
)

FEATURE_PATH = PROCESSED_DATA_DIR / "feature_28d.csv"
FEATURE_PARQUET_PATH = PROCESSED_DATA_DIR / "feature_28d.parquet"
SPLIT_PATH = PROCESSED_DATA_DIR / "split.csv"
EXCLUDED_PATH = PROCESSED_DATA_DIR / "excluded_early_withdrawn.csv"
FEATURE_DICT_PATH = PROCESSED_DATA_DIR / "feature_dictionary.csv"

# Feature configuration
COLUMNS_YAML = PROJECT_DIR / "config" / "columns.yaml"

# Models and results
MODELS_DIR = PROJECT_DIR / "models"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
PCA_PATH = MODELS_DIR / "pca.joblib"
RESULTS_DIR = PROJECT_DIR / "results"

# Pipeline and model parameters
CUTOFF_DAY = 28
WINDOW_DAYS = (14, 28, 56)
RANDOM_STATE = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)
MISSING_TOKEN = "?"
