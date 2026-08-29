"""Stage 6: differentially private training with diffprivlib.

Usage:
    python 07_privacy_dp.py [--model logreg|rf]   # omit --model to pick from a menu

Trains diffprivlib's drop-in replacement for sklearn's LogisticRegression
(objective perturbation) or RandomForestClassifier (differentially private
tree ensemble) at several privacy budgets (epsilon) and compares utility
and the stage-3 fairness metrics -- including the per-group breakdown --
against the non-private baseline, to check whether DP noise
disproportionately hurts the minority subgroup (a well-documented risk: DP
noise is typically a larger relative disturbance for underrepresented
groups with less data to average it out over).

diffprivlib is preferred over Opacus here because it targets exactly this
case: scikit-learn-style classifiers, not a neural network -- Opacus is a
PyTorch DP-SGD library and would need us to build and train a neural net
just to use it.

logreg and rf use different DP mechanisms with different privacy
-accounting inputs (logreg: a bound on each row's L2 norm; rf: a per
-feature (min, max) bound used to bound tree-split sensitivity, plus a
fixed max_depth=5 -- diffprivlib's forest doesn't expose the same
unconstrained depth the non-private RandomForestClassifier baseline uses,
since deeper trees would need more noise per split to stay private), so
each gets its own epsilon range calibrated separately rather than sharing
EPSILONS by default -- see RF_EPSILONS.
"""

from __future__ import annotations

import argparse

import numpy as np
from diffprivlib.models import LogisticRegression as DPLogisticRegression
from diffprivlib.models import RandomForestClassifier as DPRandomForestClassifier

from metrics import compute_all_metrics
from utils import RANDOM_STATE, RESULTS_DIR, load_processed_split, prompt_model_choice, save_json

EPSILONS = [0.1, 0.5, 1.0, 5.0, 10.0]
RF_EPSILONS = [0.1, 0.5, 1.0, 5.0, 10.0]


def train_dp_logreg(epsilon, X_train, y_train):
    # Objective perturbation needs a bound on each row's L2 norm for its
    # privacy accounting; computing it explicitly (rather than letting
    # diffprivlib estimate it from the data) avoids leaking extra
    # information about the data through the bound itself.
    data_norm = float(np.linalg.norm(X_train.values, axis=1).max())
    model = DPLogisticRegression(epsilon=epsilon, data_norm=data_norm, max_iter=1000,
                                  random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model, {"data_norm_bound": data_norm}


def train_dp_rf(epsilon, X_train, y_train):
    bounds = (X_train.min().values, X_train.max().values)
    model = DPRandomForestClassifier(n_estimators=10, epsilon=epsilon, bounds=bounds,
                                      classes=[0, 1], random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model, {"bounds": "per-feature min/max of X_train", "n_estimators": 10, "max_depth": 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg", "rf"], default=None)
    args = parser.parse_args()
    if args.model is None:
        args.model = prompt_model_choice()
    is_rf = args.model == "rf"

    X_train, y_train, prot_train = load_processed_split("train")
    X_test, y_test, prot_test = load_processed_split("test")

    epsilons = RF_EPSILONS if is_rf else EPSILONS
    train_fn = train_dp_rf if is_rf else train_dp_logreg

    runs = []
    mechanism_info = {}
    for epsilon in epsilons:
        dp_model, info = train_fn(epsilon, X_train, y_train)
        mechanism_info = info
        runs.append({"epsilon": epsilon, **compute_all_metrics(dp_model, X_test, y_test, prot_test)})

    results = {"model": args.model, "mechanism_info": mechanism_info, "runs": runs}
    save_json(results, RESULTS_DIR / "privacy" / f"{args.model}.json")

    for r in runs:
        group_acc = r["by_group"]["accuracy"]
        print(f"epsilon={r['epsilon']:>4}: accuracy={r['overall_accuracy']:.3f} "
              f"eq_odds_diff={r['equalized_odds_difference']:.3f} "
              f"per_group_accuracy={group_acc}")


if __name__ == "__main__":
    main()
