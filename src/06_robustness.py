"""Stage 5: adversarial robustness testing with the Adversarial Robustness
Toolbox (ART).

Usage:
    python 06_robustness.py [--model logreg|rf]

Measures how much accuracy AND the fairness metrics from stage 3 degrade
under adversarial perturbation, for the baseline model and the fairness
-mitigated model from 03_fairness.py. logreg and rf need fundamentally
different attacks, at fundamentally different perturbation scales -- so
their results, while structured identically, are NOT directly comparable
number-for-number (see below for why, measured directly rather than
assumed).

  - logreg: Fast Gradient Sign Method (FGSM), a white-box attack -- exact
    for a differentiable linear model. Uses the full test set and
    EPSILONS = [0.01, 0.05, 0.1, 0.2], one attack call per epsilon.

  - rf: HopSkipJump, a black-box (query-only) attack -- random forests
    aren't differentiable, so there's no gradient to attack. HopSkipJump
    finds the *minimum* perturbation that flips each prediction rather
    than taking a fixed budget, so it's run ONCE and the resulting
    perturbation vectors are then clipped to each of RF_EPSILONS -- one
    attack pass instead of four. Two things forced rf onto a different
    setup than logreg:
      (1) COST: a full-test-set HopSkipJump pass for both baseline and
          mitigated models was timed at ~150 minutes -- over budget -- so
          rf uses a fixed random RF_TEST_SUBSAMPLE_SIZE-row subsample
          instead (both "clean" and "under_attack" metrics use that same
          subsample, so at least the before/after comparison within rf
          stays like-for-like).
      (2) SCALE: at logreg's epsilon scale (0.01-0.2), an *unclipped*
          attack on rf still needed perturbations of 0.6-7 in
          L-infinity norm to flip most predictions -- unsurprising, since
          these features are on raw, unnormalized scales (age in 18-96,
          priors_count in 0-38) and rf's decision boundary is
          piecewise-constant (crossing an actual split threshold needs a
          real jump, unlike a smooth linear boundary where an
          infinitesimal push can flip a borderline case). logreg's
          epsilon range is simply too small to move rf at all, so rf uses
          its own, larger RF_EPSILONS -- chosen to span "no effect" to
          "most predictions flipped" instead.

Fairlearn's ExponentiatedGradient mitigator has no single model to attack
directly (it's a randomized mixture of several predictors of the base
model type), so both attacks are generated from its highest-weighted
component as a substitute model -- a standard substitute/transfer-attack
setup. Degradation is still measured on the real mitigator's predictions,
not the substitute's.
"""

from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from art.attacks.evasion import FastGradientMethod, HopSkipJump
from art.estimators.classification import SklearnClassifier

from metrics import compute_all_metrics
from utils import RANDOM_STATE, RESULTS_DIR, load_model, load_processed_split, save_json

EPSILONS = [0.01, 0.05, 0.1, 0.2]
RF_EPSILONS = [0.5, 1.0, 2.0, 5.0]
RF_TEST_SUBSAMPLE_SIZE = 200

# ART calls the wrapped model on raw numpy arrays (no column names) by
# design; sklearn's harmless "fitted with feature names" warning is
# expected here and would otherwise be printed once per epsilon per model.
warnings.filterwarnings("ignore", message="X does not have valid feature names")


def get_surrogate(mitigator):
    idx = int(np.argmax(mitigator.weights_))
    return mitigator.predictors_[idx]


def evaluate_under_fgsm(model, art_classifier, X, y, protected, epsilons) -> list[dict]:
    X_values = X.values.astype(np.float32)
    rows = []
    for eps in epsilons:
        attack = FastGradientMethod(estimator=art_classifier, eps=eps)
        X_adv = attack.generate(x=X_values)
        X_adv_df = pd.DataFrame(X_adv, columns=X.columns, index=X.index)
        rows.append({"epsilon": eps, **compute_all_metrics(model, X_adv_df, y, protected)})
    return rows


def evaluate_under_hopskipjump(model, art_classifier, X, y, protected, epsilons) -> list[dict]:
    """One expensive black-box attack pass finds each sample's minimum
    -perturbation adversarial direction; clipping that same direction to
    each L-infinity budget (instead of re-running the attack per budget)
    is what keeps this comparable in cost to FGSM's one-call-per-epsilon.
    """
    X_values = X.values.astype(np.float32)
    attack = HopSkipJump(classifier=art_classifier, max_iter=20, max_eval=200, init_eval=20, verbose=False)
    X_adv_unclipped = attack.generate(x=X_values)
    delta = X_adv_unclipped - X_values

    rows = []
    for eps in epsilons:
        X_adv = X_values + np.clip(delta, -eps, eps)
        X_adv_df = pd.DataFrame(X_adv, columns=X.columns, index=X.index)
        rows.append({"epsilon": eps, **compute_all_metrics(model, X_adv_df, y, protected)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    args = parser.parse_args()
    is_rf = args.model == "rf"

    X_test, y_test, prot_test = load_processed_split("test")
    subsample_size = None
    if is_rf:
        subsample_size = min(RF_TEST_SUBSAMPLE_SIZE, len(X_test))
        idx = X_test.sample(n=subsample_size, random_state=RANDOM_STATE).index
        X_test, y_test, prot_test = X_test.loc[idx], y_test.loc[idx], prot_test.loc[idx]

    baseline = load_model(f"baseline_{args.model}")
    mitigated = load_model(f"mitigated_{args.model}")

    baseline_art = SklearnClassifier(model=baseline)
    surrogate_art = SklearnClassifier(model=get_surrogate(mitigated))

    epsilons = RF_EPSILONS if is_rf else EPSILONS
    evaluate_under_attack = evaluate_under_hopskipjump if is_rf else evaluate_under_fgsm
    attack_name = "HopSkipJump" if is_rf else "FastGradientMethod"

    results = {
        "model": args.model,
        "attack": attack_name,
        "epsilons": epsilons,
        "test_subsample_size": subsample_size,
        "baseline": {
            "clean": compute_all_metrics(baseline, X_test, y_test, prot_test),
            "under_attack": evaluate_under_attack(baseline, baseline_art, X_test, y_test, prot_test, epsilons),
        },
        "mitigated": {
            "clean": compute_all_metrics(mitigated, X_test, y_test, prot_test),
            "under_attack": evaluate_under_attack(mitigated, surrogate_art, X_test, y_test, prot_test, epsilons),
        },
    }
    save_json(results, RESULTS_DIR / "robustness" / f"{args.model}.json")

    base_drop = results["baseline"]["clean"]["overall_accuracy"] - results["baseline"]["under_attack"][-1]["overall_accuracy"]
    mit_drop = results["mitigated"]["clean"]["overall_accuracy"] - results["mitigated"]["under_attack"][-1]["overall_accuracy"]
    print(f"[{args.model}] ({attack_name}) accuracy drop at eps={epsilons[-1]}: "
          f"baseline={base_drop:.3f}, mitigated={mit_drop:.3f}")


if __name__ == "__main__":
    main()
