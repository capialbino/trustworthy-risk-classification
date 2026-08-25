"""Stage 5: adversarial robustness testing with the Adversarial Robustness
Toolbox (ART).

Usage:
    python 06_robustness.py [--model logreg]

Runs the Fast Gradient Method (FGSM) at several perturbation budgets against
the baseline model and the fairness-mitigated model from fairness.py,
measuring how much accuracy AND the fairness metrics from stage 3 degrade.

Fairlearn's ExponentiatedGradient mitigator has no single coefficient
vector to differentiate (it's a randomized mixture of several
LogisticRegression predictors), so gradients are computed from its
highest-weighted component as a linear substitute model -- a standard
substitute/transfer-attack setup. Degradation is still measured on the real
mitigator's predictions, not the substitute's.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from art.attacks.evasion import FastGradientMethod
from art.estimators.classification import SklearnClassifier

from metrics import compute_all_metrics
from utils import RESULTS_DIR, load_model, load_processed_split, save_json

EPSILONS = [0.01, 0.05, 0.1, 0.2]

# ART calls the wrapped model on raw numpy arrays (no column names) by
# design; sklearn's harmless "fitted with feature names" warning is
# expected here and would otherwise be printed once per epsilon per model.
warnings.filterwarnings("ignore", message="X does not have valid feature names")


def get_linear_surrogate(mitigator):
    idx = int(np.argmax(mitigator.weights_))
    return mitigator.predictors_[idx]


def evaluate_under_attack(model, art_classifier, X, y, protected, epsilons) -> list[dict]:
    X_values = X.values.astype(np.float32)
    rows = []
    for eps in epsilons:
        attack = FastGradientMethod(estimator=art_classifier, eps=eps)
        X_adv = attack.generate(x=X_values)
        X_adv_df = pd.DataFrame(X_adv, columns=X.columns, index=X.index)
        rows.append({"epsilon": eps, **compute_all_metrics(model, X_adv_df, y, protected)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg"], default="logreg",
                         help="FGSM needs a differentiable linear model; RF would need a black-box attack instead.")
    args = parser.parse_args()

    X_test, y_test, prot_test = load_processed_split("test")
    baseline = load_model(f"baseline_{args.model}")
    mitigated = load_model(f"mitigated_{args.model}")

    baseline_art = SklearnClassifier(model=baseline)
    surrogate_art = SklearnClassifier(model=get_linear_surrogate(mitigated))

    results = {
        "model": args.model,
        "epsilons": EPSILONS,
        "baseline": {
            "clean": compute_all_metrics(baseline, X_test, y_test, prot_test),
            "under_attack": evaluate_under_attack(baseline, baseline_art, X_test, y_test, prot_test, EPSILONS),
        },
        "mitigated": {
            "clean": compute_all_metrics(mitigated, X_test, y_test, prot_test),
            "under_attack": evaluate_under_attack(mitigated, surrogate_art, X_test, y_test, prot_test, EPSILONS),
        },
    }
    save_json(results, RESULTS_DIR / "robustness" / f"{args.model}.json")

    base_drop = results["baseline"]["clean"]["overall_accuracy"] - results["baseline"]["under_attack"][-1]["overall_accuracy"]
    mit_drop = results["mitigated"]["clean"]["overall_accuracy"] - results["mitigated"]["under_attack"][-1]["overall_accuracy"]
    print(f"[{args.model}] accuracy drop at eps={EPSILONS[-1]}: baseline={base_drop:.3f}, mitigated={mit_drop:.3f}")


if __name__ == "__main__":
    main()
