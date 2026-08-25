"""Stage 3: bias detection and mitigation.

Usage:
    python 03_fairness.py [--model logreg|rf]

Reproduces the group-fairness metrics documented by the AEQUITAS methodology
(Calegari et al., EU Horizon project, https://aequitas-home.readthedocs.io) --
statistical parity, equalized odds, predictive parity, plus a scoped-down
counterfactual-fairness proxy (see metrics.py). AEQUITAS itself ships no
installable library (it is a methodology/platform, not a PyPI package), so
these are computed by hand using Fairlearn as the metric-computation
backend. NOTE: this is unrelated to the PyPI package literally named
"aequitas" (dssg/aequitas, U. Chicago) -- that is a different project and
is not used here.

Compares one mitigation from each of AEQUITAS's Fair-by-Design categories,
all targeting the equalized-odds gap (the specific harm -- disparate false
-positive rates -- ProPublica's original COMPAS investigation identified):

  - pre-processing:  reweighing (Kamiran & Calders, 2012) -- reweight
                      training examples so the weighted (group, label)
                      distribution is independent, then train the plain
                      classifier on the reweighted data.
  - in-processing:   Fairlearn's ExponentiatedGradient reduction.
  - post-processing: Fairlearn's ThresholdOptimizer, calibrating a
                      separate decision threshold per group on TOP of the
                      already-fitted baseline model (no retraining).

Only the in-processing model is carried forward into robustness.py and
privacy_dp.py (as "mitigated_<model>.joblib") -- extending those stages to
all three mitigations was scoped out given the timeframe; see the README.
"""

import argparse

import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import EqualizedOdds, ExponentiatedGradient

from metrics import compute_all_metrics
from utils import RESULTS_DIR, get_model, load_model, load_processed_split, save_json, save_model


def reweighing_weights(y: pd.Series, protected: pd.Series) -> np.ndarray:
    """Kamiran & Calders (2012) reweighing: each training row gets weight
    w(a, y) = P(A=a) * P(Y=y) / P(A=a, Y=y), so that under the weighted
    distribution the protected attribute and the label are independent --
    a group over-represented among positive (or negative) labels gets
    down-weighted there and up-weighted elsewhere, without changing any
    feature values or dropping any rows.
    """
    weights = np.ones(len(y))
    for a in protected.unique():
        for label in y.unique():
            mask = (protected == a) & (y == label)
            if mask.sum() == 0:
                continue
            p_a = (protected == a).mean()
            p_y = (y == label).mean()
            p_ay = mask.mean()
            weights[mask.values] = (p_a * p_y) / p_ay
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    args = parser.parse_args()

    X_train, y_train, prot_train = load_processed_split("train")
    X_test, y_test, prot_test = load_processed_split("test")

    baseline = load_model(f"baseline_{args.model}")
    baseline_metrics = compute_all_metrics(baseline, X_test, y_test, prot_test)

    # Pre-processing: reweighing, same model class as the baseline.
    preprocessed = get_model(args.model)
    preprocessed.fit(X_train, y_train, sample_weight=reweighing_weights(y_train, prot_train))
    preprocessing_metrics = compute_all_metrics(preprocessed, X_test, y_test, prot_test)

    # In-processing: Fairlearn's reductions approach.
    inprocessed = ExponentiatedGradient(estimator=get_model(args.model), constraints=EqualizedOdds())
    inprocessed.fit(X_train, y_train, sensitive_features=prot_train)
    inprocessing_metrics = compute_all_metrics(inprocessed, X_test, y_test, prot_test)

    # Post-processing: per-group thresholds on top of the already-fitted baseline.
    postprocessed = ThresholdOptimizer(
        estimator=baseline, constraints="equalized_odds",
        predict_method="predict_proba", prefit=True,
    )
    postprocessed.fit(X_train, y_train, sensitive_features=prot_train)
    postprocessing_metrics = compute_all_metrics(postprocessed, X_test, y_test, prot_test)

    results = {
        "model": args.model,
        "mitigation_methods": {
            "preprocessing": "reweighing (Kamiran & Calders, 2012)",
            "inprocessing": "fairlearn.ExponentiatedGradient(constraints=EqualizedOdds)",
            "postprocessing": "fairlearn.ThresholdOptimizer(constraints='equalized_odds', prefit on baseline)",
        },
        "baseline": baseline_metrics,
        "preprocessing": preprocessing_metrics,
        "inprocessing": inprocessing_metrics,
        "postprocessing": postprocessing_metrics,
        # Kept for backward compatibility with robustness.py / privacy_dp.py,
        # which only carry the in-processing model forward (see docstring).
        "mitigated": inprocessing_metrics,
    }
    save_model(inprocessed, f"mitigated_{args.model}")
    save_model(preprocessed, f"mitigated_preprocessing_{args.model}")
    save_model(postprocessed, f"mitigated_postprocessing_{args.model}")
    save_json(results, RESULTS_DIR / "fairness" / f"{args.model}.json")

    for name, m in [("baseline", baseline_metrics), ("pre", preprocessing_metrics),
                     ("in", inprocessing_metrics), ("post", postprocessing_metrics)]:
        print(f"[{args.model}] {name:8s} accuracy={m['overall_accuracy']:.3f} "
              f"equalized_odds_diff={m['equalized_odds_difference']:.3f}")


if __name__ == "__main__":
    main()
