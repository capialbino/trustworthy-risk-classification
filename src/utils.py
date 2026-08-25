"""Shared paths, I/O helpers, and model factory used by every pipeline stage.

Kept here (rather than duplicated per-script) because every stage needs the
same processed-data layout, the same JSON result format, and the same model
constructors -- this is reused, not speculative, abstraction.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

RANDOM_STATE = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

PROTECTED_ATTR = "race_binary"  # African-American vs Caucasian, see 01_data_prep.py
LABEL_COL = "two_year_recid"


def save_json(obj: dict, path: Path) -> None:
    """Write a JSON-serializable dict to disk, creating parent dirs as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def load_processed_split(split: str) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load one of the train/test splits written by 01_data_prep.py.

    Returns (X, y, protected_attribute_series). X excludes the label and the
    protected attribute so models never train directly on race.
    """
    df = pd.read_csv(DATA_PROCESSED_DIR / f"{split}.csv")
    y = df[LABEL_COL]
    protected = df[PROTECTED_ATTR]
    X = df.drop(columns=[LABEL_COL, PROTECTED_ATTR])
    return X, y, protected


def get_model(name: str):
    """Model factory. 'logreg' is the primary model used across all pillars;
    'rf' is included for the stretch-goal comparison since sklearn's
    RandomForestClassifier needs no special-casing at construction time
    (unlike SHAP/ART downstream, where the two models genuinely need
    different explainer/attack code -- not handled here).
    """
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression

        return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_STATE)
    raise ValueError(f"Unknown model name: {name!r}. Expected 'logreg' or 'rf'.")


def save_model(model, name: str) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / f"{name}.joblib")


def load_model(name: str):
    return joblib.load(MODELS_DIR / f"{name}.joblib")
