"""Stage 5: adversarial robustness testing with the Adversarial Robustness
Toolbox (ART).

Usage:
    python 06_robustness.py [--model logreg|rf]   # omit --model to pick from a menu

Measures how much accuracy AND the fairness metrics from stage 3 degrade
under adversarial perturbation, for all 4 models from 03_fairness.py:
baseline plus its 3 mitigations (preprocessing/DIR, inprocessing/
ExponentiatedGradient, postprocessing/ThresholdOptimizer) -- so a mitigation
can be checked for whether it costs robustness, not just whether it improves
the group-fairness numbers in 03_fairness.py. logreg and rf need
fundamentally different attacks, at fundamentally different perturbation
scales -- so their results, while structured identically, are NOT directly
comparable number-for-number (see below for why, measured directly rather
than assumed).

  - logreg: Fast Gradient Sign Method (FGSM), a white-box attack -- exact
    for a differentiable linear model. Uses the full test set and
    EPSILONS = [0.01, 0.05, 0.1, 0.2], one attack call per epsilon.

  - rf: HopSkipJump, a black-box (query-only) attack -- random forests
    aren't differentiable, so there's no gradient to attack. HopSkipJump
    finds the *minimum* perturbation that flips each prediction rather
    than taking a fixed budget, so it's run ONCE per distinct attack target
    and the resulting perturbation vectors are then clipped to each of
    RF_EPSILONS. Two things forced rf onto a different setup than logreg:
      (1) COST: a full-test-set HopSkipJump pass was timed at ~150 minutes
          for 2 attack targets -- over budget -- so rf uses a fixed random
          RF_TEST_SUBSAMPLE_SIZE-row subsample instead (both "clean" and
          "under_attack" metrics use that same subsample, so at least the
          before/after comparison within rf stays like-for-like).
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

Per-stage attack targets (what generates the adversarial examples) vs. the
real model (what's actually evaluated on them) differ for 2 of the 4 stages,
both substitute/transfer-attack setups -- degradation is always measured on
the real stage model's predictions, never the substitute's:
  - inprocessing: fairlearn's ExponentiatedGradient has no single model to
    attack directly (it's a randomized mixture of several predictors of the
    base model type) -- attacked via its highest-weighted component instead.
  - postprocessing: ThresholdOptimizer(prefit=True) never retrains anything,
    it only recalibrates a per-group decision threshold on top of the
    already-fitted baseline -- so its attack target *is* the baseline model.
    Since the attack target and the input (X_test) are then identical to
    the baseline stage's, the same HopSkipJump/FGSM pass is reused rather
    than re-run (see adv_cache below) -- this is exact, not an
    approximation, because it's the literal same underlying model being
    attacked, not a substitute for it.
  - preprocessing gets its own attack pass: it's a genuinely different
    fitted model (trained on DIR-repaired features), attacked directly (not
    via a substitute) but in its own, repaired feature space -- the DIR
    transform is refit here, deterministically, since 03_fairness.py
    doesn't persist the fitted transformer itself.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from art.attacks.evasion import FastGradientMethod, HopSkipJump
from art.estimators.classification import SklearnClassifier

from metrics import compute_all_metrics
from utils import (
    RANDOM_STATE,
    RESULTS_DIR,
    load_model,
    load_processed_split,
    prompt_model_choice,
    save_json,
)

EPSILONS = [0.01, 0.05, 0.1, 0.2]
RF_EPSILONS = [0.5, 1.0, 2.0, 5.0]
RF_TEST_SUBSAMPLE_SIZE = 200

# ART calls the wrapped model on raw numpy arrays (no column names) by
# design; sklearn's harmless "fitted with feature names" warning is
# expected here and would otherwise be printed once per epsilon per model.
warnings.filterwarnings("ignore", message="X does not have valid feature names")


def _load_fairness03():
    """03_fairness.py isn't an importable module name (leading digit), so
    it's loaded by file path -- needed here only for DisparateImpactRemover
    and NUMERIC_FEATURES, to reproduce the preprocessing stage's exact
    repaired feature space (see 04_explain_shap.py, which needs the same
    thing for the same reason).
    """
    src_dir = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("fairness03", src_dir / "03_fairness.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["fairness03"] = module
    spec.loader.exec_module(module)
    return module


def get_surrogate(mitigator):
    idx = int(np.argmax(mitigator.weights_))
    return mitigator.predictors_[idx]


def generate_adversarial_examples(attack_target, X, epsilons, is_rf) -> list[pd.DataFrame]:
    """One attack run against attack_target, returning one perturbed
    DataFrame per epsilon. rf clips a single unclipped HopSkipJump pass to
    each budget (see module docstring); logreg calls FGSM once per epsilon
    since it's cheap enough not to need that shortcut.
    """
    art_classifier = SklearnClassifier(model=attack_target)
    X_values = X.values.astype(np.float32)

    if is_rf:
        attack = HopSkipJump(classifier=art_classifier, max_iter=20, max_eval=200, init_eval=20, verbose=False)
        X_adv_unclipped = attack.generate(x=X_values)
        delta = X_adv_unclipped - X_values
        return [pd.DataFrame(X_values + np.clip(delta, -eps, eps), columns=X.columns, index=X.index)
                for eps in epsilons]

    out = []
    for eps in epsilons:
        attack = FastGradientMethod(estimator=art_classifier, eps=eps)
        X_adv = attack.generate(x=X_values)
        out.append(pd.DataFrame(X_adv, columns=X.columns, index=X.index))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg", "rf"], default=None)
    parser.add_argument("--full-test-set", action="store_true",
                         help="For rf: skip the RF_TEST_SUBSAMPLE_SIZE subsample and run "
                              "HopSkipJump on the entire test set (much slower -- see module docstring).")
    args = parser.parse_args()
    if args.model is None:
        args.model = prompt_model_choice()
    is_rf = args.model == "rf"

    X_train, _, prot_train = load_processed_split("train")
    X_test, y_test, prot_test = load_processed_split("test")
    subsample_size = None
    if is_rf and not args.full_test_set:
        subsample_size = min(RF_TEST_SUBSAMPLE_SIZE, len(X_test))
        idx = X_test.sample(n=subsample_size, random_state=RANDOM_STATE).index
        X_test, y_test, prot_test = X_test.loc[idx], y_test.loc[idx], prot_test.loc[idx]

    baseline = load_model(f"baseline_{args.model}")
    preprocessed = load_model(f"mitigated_preprocessing_{args.model}")
    mitigator = load_model(f"mitigated_{args.model}")
    postprocessed = load_model(f"mitigated_postprocessing_{args.model}")

    fairness03 = _load_fairness03()
    dir_ = fairness03.DisparateImpactRemover(fairness03.NUMERIC_FEATURES, repair_level=1.0)
    dir_.fit(X_train, prot_train)
    X_test_repaired = dir_.transform(X_test, prot_test)

    epsilons = RF_EPSILONS if is_rf else EPSILONS
    attack_name = "HopSkipJump" if is_rf else "FastGradientMethod"

    # (attack_target, real_model, X_for_this_stage). postprocessing reuses
    # baseline's exact (attack_target, X) pair -- see adv_cache below.
    stage_defs = {
        "baseline": (baseline, baseline, X_test),
        "preprocessing": (preprocessed, preprocessed, X_test_repaired),
        "inprocessing": (get_surrogate(mitigator), mitigator, X_test),
        "postprocessing": (baseline, postprocessed, X_test),
    }

    adv_cache: dict[tuple[int, int], list[pd.DataFrame]] = {}
    stage_results = {}
    for stage, (attack_target, real_model, X_stage) in stage_defs.items():
        cache_key = (id(attack_target), id(X_stage))
        reused = cache_key in adv_cache
        if not reused:
            adv_cache[cache_key] = generate_adversarial_examples(attack_target, X_stage, epsilons, is_rf)
        adv_examples = adv_cache[cache_key]
        stage_results[stage] = {
            "clean": compute_all_metrics(real_model, X_stage, y_test, prot_test),
            "under_attack": [
                {"epsilon": eps, **compute_all_metrics(real_model, X_adv, y_test, prot_test)}
                for eps, X_adv in zip(epsilons, adv_examples)
            ],
        }
        print(f"[{args.model}] {stage}: attack {'reused from baseline' if reused else 'computed'}")

    results = {
        "model": args.model,
        "attack": attack_name,
        "epsilons": epsilons,
        "test_subsample_size": subsample_size,
        **stage_results,
        # Kept for backward compatibility with anything reading the old
        # baseline/mitigated-only shape (mirrors 03_fairness.py's alias).
        "mitigated": stage_results["inprocessing"],
    }
    save_json(results, RESULTS_DIR / "robustness" / f"{args.model}.json")

    for stage in ["baseline", "preprocessing", "inprocessing", "postprocessing"]:
        drop = (stage_results[stage]["clean"]["overall_accuracy"]
                - stage_results[stage]["under_attack"][-1]["overall_accuracy"])
        print(f"[{args.model}] ({attack_name}) {stage:15s} accuracy drop at eps={epsilons[-1]}: {drop:.3f}")


if __name__ == "__main__":
    main()
