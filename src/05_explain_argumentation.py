"""Stage 4b: argumentation-based explanations, grounded in Dung's (1995)
abstract argumentation framework (AF).

Usage:
    python 05_explain_argumentation.py [--model logreg] [--n-examples 5]

For a fitted logistic-regression prediction, each feature's contribution to
the logit (coefficient x mean-centered value -- the same linear decomposition
SHAP's LinearExplainer computes) becomes one argument for HIGH_RISK or
LOW_RISK. Arguments attack same-strength-or-weaker arguments for the
opposite conclusion (a standard weighted-argumentation defeat rule: a
stronger piece of evidence defeats a strictly weaker, conflicting one). The
grounded extension is then computed with the textbook iterative procedure:
repeatedly accept every argument with no surviving attacker, and discard
whatever it attacks.

No existing AF library is used (see the project README for why: a
suitable one exists on PyPI -- `python-argumentation` -- but it would only
save the ~20-line grounded-semantics loop below; the feature-to-argument
extraction and defeat rule still have to be written by hand either way, so
a dependency wasn't worth adding under the deadline).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np

from utils import RESULTS_DIR, load_model, load_processed_split, save_json

HIGH_RISK = "HIGH_RISK"
LOW_RISK = "LOW_RISK"


@dataclass(frozen=True)
class Argument:
    id: str
    claim: str
    feature: str
    feature_value: float
    strength: float


class DungFramework:
    """A minimal abstract argumentation framework: a set of arguments plus a
    binary attack relation, with grounded-semantics evaluation.
    """

    def __init__(self):
        self.arguments: dict[str, Argument] = {}
        self.attacks: set[tuple[str, str]] = set()

    def add_argument(self, arg: Argument) -> None:
        self.arguments[arg.id] = arg

    def add_attack(self, attacker_id: str, attacked_id: str) -> None:
        self.attacks.add((attacker_id, attacked_id))

    def grounded_extension(self) -> set[str]:
        """Iteratively accept every argument with no remaining attacker, then
        remove it and everything it attacks from the graph, and repeat.
        This is the standard characterisation of Dung's grounded semantics:
        the least fixed point that results is unique and always exists
        (unlike preferred/stable extensions), which is why it's the natural
        choice for a deterministic, always-defined explanation.
        """
        remaining_args = set(self.arguments.keys())
        remaining_attacks = set(self.attacks)
        accepted: set[str] = set()

        while True:
            attacked_ids = {t for (_, t) in remaining_attacks}
            unattacked = remaining_args - attacked_ids
            if not unattacked:
                break

            accepted |= unattacked
            defeated = unattacked | {t for (s, t) in remaining_attacks if s in unattacked}
            remaining_args -= defeated
            remaining_attacks = {
                (s, t) for (s, t) in remaining_attacks if s in remaining_args and t in remaining_args
            }

        return accepted


def build_framework(coefs: np.ndarray, feature_names: list[str], row: np.ndarray,
                     background_mean: np.ndarray, min_strength: float = 1e-3) -> DungFramework:
    """One argument per feature whose (coefficient x mean-centered value)
    contribution to the logit exceeds min_strength. A stronger argument
    attacks every strictly weaker argument for the opposite claim -- this
    asymmetric, strength-ordered attack relation is what lets the grounded
    extension resolve to a non-empty, unique justified set instead of the
    empty set that plain symmetric rebuttal would produce.
    """
    contributions = coefs * (row - background_mean)

    framework = DungFramework()
    for feature, value, contribution in zip(feature_names, row, contributions):
        if abs(contribution) < min_strength:
            continue
        claim = HIGH_RISK if contribution > 0 else LOW_RISK
        framework.add_argument(Argument(
            id=feature, claim=claim, feature=feature,
            feature_value=float(value), strength=abs(float(contribution)),
        ))

    args = list(framework.arguments.values())
    for a in args:
        for b in args:
            if a.claim != b.claim and a.strength > b.strength:
                framework.add_attack(a.id, b.id)

    return framework


def explain_prediction(model, feature_names, row, background_mean) -> dict:
    framework = build_framework(model.coef_[0], feature_names, row.values, background_mean)
    justified = framework.grounded_extension()
    defeated = set(framework.arguments) - justified

    def describe(ids):
        return sorted((
            {"feature": a.feature, "value": a.feature_value, "claim": a.claim, "strength": a.strength}
            for aid, a in framework.arguments.items() if aid in ids
        ), key=lambda d: -d["strength"])

    predicted_claim = HIGH_RISK if model.predict(row.to_frame().T)[0] == 1 else LOW_RISK
    return {
        "predicted_claim": predicted_claim,
        "justified_arguments": describe(justified),
        "defeated_arguments": describe(defeated),
        "n_arguments": len(framework.arguments),
        "n_attacks": len(framework.attacks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg"], default="logreg",
                         help="The linear coef*value decomposition requires a linear model.")
    parser.add_argument("--n-examples", type=int, default=5)
    args = parser.parse_args()

    X_train, _, _ = load_processed_split("train")
    X_test, y_test, prot_test = load_processed_split("test")
    model = load_model(f"baseline_{args.model}")
    background_mean = X_train.mean().values

    examples = []
    for i in range(min(args.n_examples, len(X_test))):
        row = X_test.iloc[i]
        explanation = explain_prediction(model, list(X_test.columns), row, background_mean)
        examples.append({
            "index": int(X_test.index[i]),
            "true_label": int(y_test.iloc[i]),
            "race": "African-American" if prot_test.iloc[i] == 1 else "Caucasian",
            **explanation,
        })

    save_json(
        {"model": args.model, "examples": examples},
        RESULTS_DIR / "explain_argumentation" / f"{args.model}_examples.json",
    )
    print(f"Saved argumentation explanations for {len(examples)} examples to results/explain_argumentation/")


if __name__ == "__main__":
    main()
