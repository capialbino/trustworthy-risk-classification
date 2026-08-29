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


MODEL_CHOICES = ["logreg", "rf"]


def prompt_model_choice() -> str:
    """Interactive menu asking which model (logreg|rf) this run applies to.

    Used by every pipeline script's --model argument (default=None) when the
    flag is omitted on the command line, instead of silently falling back to
    one model -- added after a real mistake where a silent "logreg" default
    made it easy to run a stage against the wrong model without noticing
    (e.g. the file-collision bug where an RF run's unparameterized output
    silently overwrote a logreg figure).
    """
    while True:
        print("Quale modello?")
        for i, name in enumerate(MODEL_CHOICES, start=1):
            print(f"  {i}) {name}")
        choice = input(f"> [1-{len(MODEL_CHOICES)}] ").strip().lower()
        if choice in MODEL_CHOICES:
            return choice
        if choice.isdigit() and 1 <= int(choice) <= len(MODEL_CHOICES):
            return MODEL_CHOICES[int(choice) - 1]
        print("Scelta non valida, riprova.\n")


STAGE_CHOICES = ["baseline", "preprocessing", "inprocessing", "postprocessing"]
STAGE_LABEL = {
    "baseline": "baseline (no mitigation)",
    "preprocessing": "pre-processing (Disparate Impact Remover)",
    "inprocessing": "in-processing (ExponentiatedGradient)",
    "postprocessing": "post-processing (ThresholdOptimizer)",
}


def prompt_stage_choice() -> str:
    """Interactive menu asking which fairness stage (baseline or one of the
    3 mitigations from 03_fairness.py) this run applies to -- same rationale
    as prompt_model_choice: silently defaulting to one stage made it too
    easy to explain/attack/audit the wrong model without noticing.
    """
    while True:
        print("Quale stage (baseline o mitigazione)?")
        for i, name in enumerate(STAGE_CHOICES, start=1):
            print(f"  {i}) {name} -- {STAGE_LABEL[name]}")
        choice = input(f"> [1-{len(STAGE_CHOICES)}] ").strip().lower()
        if choice in STAGE_CHOICES:
            return choice
        if choice.isdigit() and 1 <= int(choice) <= len(STAGE_CHOICES):
            return STAGE_CHOICES[int(choice) - 1]
        print("Scelta non valida, riprova.\n")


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
