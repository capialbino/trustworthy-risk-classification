"""Stage 6: differentially private training with diffprivlib.

Usage:
    python 07_privacy_dp.py [--model logreg]

Trains diffprivlib's drop-in replacement for sklearn's LogisticRegression
(objective-perturbation DP-SGD) at several privacy budgets (epsilon) and
compares utility and the stage-3 fairness metrics -- including the
per-group breakdown -- against the non-private baseline, to check whether
DP noise disproportionately hurts the minority subgroup (a well-documented
risk: DP noise is typically a larger relative disturbance for
underrepresented groups with less data to average it out over).

diffprivlib is preferred over Opacus here because it targets exactly this
case: a scikit-learn-style classifier (LogisticRegression), not a neural
network -- Opacus is a PyTorch DP-SGD library and would need us to build
and train a neural net just to use it.
"""

import argparse

import numpy as np
from diffprivlib.models import LogisticRegression as DPLogisticRegression

from metrics import compute_all_metrics
from utils import RANDOM_STATE, RESULTS_DIR, load_processed_split, save_json

EPSILONS = [0.1, 0.5, 1.0, 5.0, 10.0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg"], default="logreg",
                         help="diffprivlib's DP model used here mirrors the baseline's sklearn LogisticRegression.")
    args = parser.parse_args()

    X_train, y_train, prot_train = load_processed_split("train")
    X_test, y_test, prot_test = load_processed_split("test")

    # Objective perturbation needs a bound on each row's L2 norm for its
    # privacy accounting; computing it explicitly (rather than letting
    # diffprivlib estimate it from the data) avoids leaking extra
    # information about the data through the bound itself.
    data_norm = float(np.linalg.norm(X_train.values, axis=1).max())

    runs = []
    for epsilon in EPSILONS:
        dp_model = DPLogisticRegression(epsilon=epsilon, data_norm=data_norm, max_iter=1000,
                                          random_state=RANDOM_STATE)
        dp_model.fit(X_train, y_train)
        runs.append({"epsilon": epsilon, **compute_all_metrics(dp_model, X_test, y_test, prot_test)})

    results = {"model": args.model, "data_norm_bound": data_norm, "runs": runs}
    save_json(results, RESULTS_DIR / "privacy" / f"{args.model}.json")

    for r in runs:
        group_acc = r["by_group"]["accuracy"]
        print(f"epsilon={r['epsilon']:>4}: accuracy={r['overall_accuracy']:.3f} "
              f"eq_odds_diff={r['equalized_odds_difference']:.3f} "
              f"per_group_accuracy={group_acc}")


if __name__ == "__main__":
    main()
