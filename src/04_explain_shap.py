"""Stage 4a: SHAP feature-attribution explanations (baseline explainability).

Usage:
    python 04_explain_shap.py [--model logreg|rf] [--stage baseline|preprocessing|inprocessing|postprocessing] [--n-examples 5]
    # omit --model / --stage to pick from a menu

Explains any of the 4 models produced by 03_fairness.py (baseline plus its 3
mitigations), so SHAP's feature attributions can be compared across stages --
e.g. to check whether a mitigation that targets race actually reduces the
weight SHAP puts on features that are themselves correlated with race (age,
priors_count -- see notebooks/01_eda.ipynb), not just whether it improves
the group-fairness metrics in 03_fairness.py.

Uses shap.LinearExplainer for logreg (exact, not sampling-based, for linear
models) and shap.TreeExplainer for rf (exact for tree ensembles too, via
Lundberg et al.'s polynomial-time tree algorithm -- not an approximation
like KernelExplainer would be). TreeExplainer on a binary
RandomForestClassifier returns a list of two (n_samples, n_features) arrays,
one per class, plus expected_value as a length-2 array; only the positive
-class slot ([1]) is used below, to match predict_proba's column
convention used everywhere else in this project.

Stage handling -- only "baseline" and "preprocessing" are raw sklearn
estimators SHAP's exact explainers accept directly:
  - preprocessing: same explainer as baseline, just fit/evaluated on the
    DIR-repaired features (the DIR transform is refit here, deterministically,
    since 03_fairness.py doesn't persist the fitted transformer itself).
  - inprocessing: fairlearn's ExponentiatedGradient is a *weighted mixture*
    of several fitted predictors, not one estimator with coef_/tree
    structure -- SHAP can't explain the mixture directly. We explain its
    highest-weighted component instead (same surrogate approach
    06_robustness.py uses for attack generation), and label the output
    accordingly; this is an approximation of the mixture, not exact.
  - postprocessing: ThresholdOptimizer(prefit=True) wraps the *already
    -fitted baseline* and only recalibrates a per-group decision threshold
    on top -- it never changes what drives the underlying probability, so
    its SHAP attributions are identical to the baseline's by construction.
    What differs is which side of the (group-specific) threshold a given
    probability falls on, which is why predicted_proba/predicted_label below
    are always read from the real stage model via metrics.py, never
    recomputed as `>= 0.5` (that would be wrong for postprocessing, which
    doesn't use a single global cutoff).
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from metrics import model_predict, predict_proba_positive
from utils import (
    RESULTS_DIR,
    load_model,
    load_processed_split,
    prompt_model_choice,
    prompt_stage_choice,
    save_json,
)


def _load_fairness03():
    """03_fairness.py isn't an importable module name (leading digit), so
    it's loaded by file path -- needed here only for the DisparateImpactRemover
    class and NUMERIC_FEATURES, to reproduce the exact preprocessing-stage
    features SHAP must explain.
    """
    src_dir = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location("fairness03", src_dir / "03_fairness.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["fairness03"] = module
    spec.loader.exec_module(module)
    return module


def load_stage(model_name: str, stage: str, X_train, X_test, prot_train, prot_test):
    """Returns (explain_target, X_train_for_shap, X_test_for_shap, real_model,
    is_surrogate) for the given stage:
      - explain_target: the raw sklearn estimator SHAP's explainer runs on.
      - real_model: the actual stage model (may differ from explain_target
        for inprocessing/postprocessing) -- used for predicted_proba/label.
      - is_surrogate: True only for inprocessing, where explain_target is an
        approximation of real_model, not real_model itself.
    """
    if stage == "baseline":
        model = load_model(f"baseline_{model_name}")
        return model, X_train, X_test, model, False

    if stage == "preprocessing":
        fairness03 = _load_fairness03()
        dir_ = fairness03.DisparateImpactRemover(fairness03.NUMERIC_FEATURES, repair_level=1.0)
        dir_.fit(X_train, prot_train)
        X_train_r = dir_.transform(X_train, prot_train)
        X_test_r = dir_.transform(X_test, prot_test)
        model = load_model(f"mitigated_preprocessing_{model_name}")
        return model, X_train_r, X_test_r, model, False

    if stage == "inprocessing":
        mitigator = load_model(f"mitigated_{model_name}")
        idx = int(np.argmax(mitigator.weights_))
        surrogate = mitigator.predictors_[idx]
        return surrogate, X_train, X_test, mitigator, True

    if stage == "postprocessing":
        postprocessed = load_model(f"mitigated_postprocessing_{model_name}")
        baseline = load_model(f"baseline_{model_name}")
        # ThresholdOptimizer(prefit=True) never retrains the base estimator --
        # its predict_proba surface *is* the baseline's, so the baseline is
        # what SHAP should explain; predictions/labels still come from the
        # real postprocessed model (see module docstring).
        return baseline, X_train, X_test, postprocessed, False

    raise ValueError(f"Unknown stage: {stage!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg", "rf"], default=None)
    parser.add_argument("--stage", choices=["baseline", "preprocessing", "inprocessing", "postprocessing"],
                         default=None)
    parser.add_argument("--n-examples", type=int, default=5)
    args = parser.parse_args()
    if args.model is None:
        args.model = prompt_model_choice()
    if args.stage is None:
        args.stage = prompt_stage_choice()

    X_train, _, prot_train = load_processed_split("train")
    X_test, y_test, prot_test = load_processed_split("test")

    explain_target, X_train_shap, X_test_shap, real_model, is_surrogate = load_stage(
        args.model, args.stage, X_train, X_test, prot_train, prot_test
    )

    if args.model == "logreg":
        explainer = shap.LinearExplainer(explain_target, X_train_shap)
        shap_values = explainer.shap_values(X_test_shap)
        expected_value = explainer.expected_value
    else:
        explainer = shap.TreeExplainer(explain_target, X_train_shap)
        shap_values = explainer.shap_values(X_test_shap)[1]
        expected_value = explainer.expected_value[1]

    examples = []
    for i in range(min(args.n_examples, len(X_test_shap))):
        row = X_test_shap.iloc[i]
        contributions = sorted(
            zip(X_test_shap.columns, shap_values[i]), key=lambda kv: abs(kv[1]), reverse=True
        )
        # Always read the prediction from the *real* stage model (via
        # metrics.py's dispatch, which already handles plain sklearn,
        # ExponentiatedGradient, and ThresholdOptimizer uniformly) -- never
        # re-derive it as `proba >= 0.5`, since that would be wrong for
        # postprocessing's per-group thresholds.
        one_row_X = row.to_frame().T
        one_row_prot = prot_test.iloc[[i]]
        predicted_proba = predict_proba_positive(real_model, one_row_X, one_row_prot)
        predicted_label = model_predict(real_model, one_row_X, one_row_prot)
        examples.append({
            "index": int(X_test_shap.index[i]),
            "true_label": int(y_test.iloc[i]),
            "predicted_proba": float(np.asarray(predicted_proba).reshape(-1)[0]),
            "predicted_label": int(np.asarray(predicted_label).reshape(-1)[0]),
            "race": "African-American" if prot_test.iloc[i] == 1 else "Caucasian",
            "base_value": float(expected_value),
            "feature_contributions": [
                {"feature": f, "value": float(row[f]), "shap_value": float(v)}
                for f, v in contributions
            ],
        })

    out_dir = RESULTS_DIR / "explain_shap"
    save_json(
        {"model": args.model, "stage": args.stage, "is_surrogate": is_surrogate, "examples": examples},
        out_dir / f"{args.model}_{args.stage}_examples.json",
    )

    plt.figure()
    shap.summary_plot(shap_values, X_test_shap, show=False)
    plt.tight_layout()
    plt.savefig(out_dir / f"{args.model}_{args.stage}_summary.png", dpi=150)

    surrogate_note = " (SHAP explains the mixture's highest-weighted component, an approximation)" if is_surrogate else ""
    print(f"[{args.model}/{args.stage}] Saved SHAP explanations for {len(examples)} examples"
          f"{surrogate_note} to results/explain_shap/")


if __name__ == "__main__":
    main()
