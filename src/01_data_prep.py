"""Stage 1: load, clean, and split the COMPAS recidivism dataset.

Usage:
    python 01_data_prep.py [--test-size 0.3] [--seed 42]

Downloads compas-scores-two-years.csv from the ProPublica GitHub repo (if not
already cached in data/raw/), applies the filtering rules from ProPublica's
own analysis (Angwin et al., "Machine Bias", 2016), builds a binary protected
attribute, and writes stratified train/test splits to data/processed/.
"""

import argparse
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from utils import DATA_PROCESSED_DIR, DATA_RAW_DIR, RANDOM_STATE, save_json

COMPAS_URL = (
    "https://raw.githubusercontent.com/propublica/compas-analysis/"
    "master/compas-scores-two-years.csv"
)
RAW_FILE = DATA_RAW_DIR / "compas-scores-two-years.csv"

# Features used to predict recidivism. Deliberately excludes decile_score and
# score_text: those ARE the COMPAS tool's own output, so including them would
# leak the thing we're trying to independently model. race is also excluded
# from the feature matrix (kept only as the protected attribute) so the
# baseline model is fairness-through-blindness by default -- step 2 measures
# whether that's actually sufficient.
NUMERIC_FEATURES = [
    "age",
    "priors_count",
    "juv_fel_count",
    "juv_misd_count",
    "juv_other_count",
]
CATEGORICAL_FEATURES = ["sex", "age_cat", "c_charge_degree"]
LABEL_COL = "two_year_recid"


def download_raw() -> pd.DataFrame:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_FILE.exists():
        urllib.request.urlretrieve(COMPAS_URL, RAW_FILE)
    return pd.read_csv(RAW_FILE)


def apply_propublica_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduces the row-filtering rules from ProPublica's own COMPAS
    analysis notebook: charge date must be within 30 days of arrest (else
    the linked charge is unreliable), recidivism flag must be known, and
    ordinary traffic offenses ('O') are excluded as out of scope for the
    risk instrument.
    """
    return df[
        (df["days_b_screening_arrest"] <= 30)
        & (df["days_b_screening_arrest"] >= -30)
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
        & (df["score_text"] != "N/A")
    ].copy()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Restrict to African-American / Caucasian defendants (the standard
    binary split used throughout the fairness literature on this dataset,
    including the original ProPublica analysis) and one-hot encode
    categoricals.
    """
    df = df[df["race"].isin(["African-American", "Caucasian"])].copy()
    df["race_binary"] = (df["race"] == "African-American").astype(int)

    keep_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["race_binary", LABEL_COL]
    df = df[keep_cols].dropna()

    # dtype=int (not the pandas default bool) keeps every downstream consumer
    # (SHAP's plotting, ART, diffprivlib) working with a uniform numeric dtype.
    df = pd.get_dummies(df, columns=CATEGORICAL_FEATURES, drop_first=True, dtype=int)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    raw = download_raw()
    filtered = apply_propublica_filters(raw)
    features = build_features(filtered)

    train_df, test_df = train_test_split(
        features,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=features[[LABEL_COL, "race_binary"]],
    )

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(DATA_PROCESSED_DIR / "train.csv", index=False)
    test_df.to_csv(DATA_PROCESSED_DIR / "test.csv", index=False)

    summary = {
        "raw_rows": len(raw),
        "rows_after_propublica_filters": len(filtered),
        "rows_after_race_binary_restriction": len(features),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "feature_columns": [c for c in train_df.columns if c not in (LABEL_COL, "race_binary")],
        "label_base_rate": float(features[LABEL_COL].mean()),
        "group_counts": features["race_binary"].value_counts().to_dict(),
        "group_label": {0: "Caucasian", 1: "African-American"},
    }
    save_json(summary, DATA_PROCESSED_DIR / "prep_summary.json")
    print(f"Wrote {len(train_df)} train / {len(test_df)} test rows to {DATA_PROCESSED_DIR}")


if __name__ == "__main__":
    main()
