"""Stage 4b: argumentation-based explanations, grounded in Dung's (1995)
abstract argumentation framework (AF).

Usage:
    python 04_explain_shap.py --model logreg --stage baseline   # must run first, see below
    python 05_explain_argumentation.py [--model logreg|rf] [--stage baseline|preprocessing|inprocessing|postprocessing]
    # omit --model / --stage to pick from a menu

Reads the SHAP attributions already computed and saved by 04_explain_shap.py
(results/explain_shap/<model>_<stage>_examples.json) and layers Dung's
grounded semantics on top of them: each feature's SHAP value becomes one
argument for HIGH_RISK or LOW_RISK, arguments attack same-strength-or-weaker
arguments for the opposite conclusion (a standard weighted-argumentation
defeat rule: a stronger piece of evidence defeats a strictly weaker,
conflicting one), and the grounded extension is computed with the textbook
iterative procedure: repeatedly accept every argument with no surviving
attacker, and discard whatever it attacks.

Running this across all 4 stages for the same model lets you check whether
a fairness mitigation actually changes *which* argument wins for a given
individual, not just whether it improves the group-fairness numbers in
03_fairness.py -- e.g. for one African-American, age=22, priors_count=0
example, DIR (preprocessing) flips the justified argument from `age` (HIGH_RISK)
to `priors_count` (LOW_RISK); ExponentiatedGradient (inprocessing) changes the
predicted_label itself; ThresholdOptimizer (postprocessing) leaves every
argument identical to baseline (see 04_explain_shap.py's docstring for why)
and only the model's actual decision differs.

Reusing SHAP's attributions (rather than recomputing coefficient x value by
hand, as an earlier version of this script did) is what makes this
model-agnostic: SHAP already has an exact, model-appropriate attribution
method for both models used in this project (LinearExplainer for logreg,
TreeExplainer for rf -- neither of which the argumentation module needs to
know anything about), so this script only has to implement the one part
that's actually novel here: the attack relation and grounded-semantics
evaluation, not a second feature-attribution method.

No existing AF library is used (see the project README for why: a
suitable one exists on PyPI -- `python-argumentation` -- but it would only
save the ~20-line grounded-semantics loop below; the argument-construction
and defeat-rule design still have to be written by hand either way, so a
dependency wasn't worth adding under the deadline).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from utils import RESULTS_DIR, load_json, prompt_model_choice, prompt_stage_choice, save_json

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


def build_framework(feature_contributions: list[dict], min_strength: float = 1e-3) -> DungFramework:
    """One argument per feature whose SHAP value exceeds min_strength. A
    stronger argument attacks every strictly weaker argument for the
    opposite claim -- this asymmetric, strength-ordered attack relation is
    what lets the grounded extension resolve to a non-empty, unique
    justified set instead of the empty set that plain symmetric rebuttal
    would produce.
    """
    framework = DungFramework()
    for c in feature_contributions:
        strength = abs(c["shap_value"])
        if strength < min_strength:
            continue
        claim = HIGH_RISK if c["shap_value"] > 0 else LOW_RISK
        framework.add_argument(Argument(
            id=c["feature"], claim=claim, feature=c["feature"],
            feature_value=c["value"], strength=strength,
        ))

    args = list(framework.arguments.values())
    for a in args:
        for b in args:
            if a.claim != b.claim and a.strength > b.strength:
                framework.add_attack(a.id, b.id)

    return framework


def explain_prediction(feature_contributions: list[dict], predicted_label: int) -> dict:
    """predicted_label must be the stage model's actual hard decision (from
    metrics.py's model_predict, as saved by 04_explain_shap.py) -- not
    re-derived from predicted_proba >= 0.5 here, since that threshold is
    wrong for postprocessing (ThresholdOptimizer applies a *per-group*
    threshold, not one global 0.5 cutoff).
    """
    framework = build_framework(feature_contributions)
    justified = framework.grounded_extension()
    defeated = set(framework.arguments) - justified

    def describe(ids):
        return sorted((
            {"feature": a.feature, "value": a.feature_value, "claim": a.claim, "strength": a.strength}
            for aid, a in framework.arguments.items() if aid in ids
        ), key=lambda d: -d["strength"])

    predicted_claim = HIGH_RISK if predicted_label == 1 else LOW_RISK
    return {
        "predicted_claim": predicted_claim,
        "justified_arguments": describe(justified),
        "defeated_arguments": describe(defeated),
        "n_arguments": len(framework.arguments),
        "n_attacks": len(framework.attacks),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg", "rf"], default=None)
    parser.add_argument("--stage", choices=["baseline", "preprocessing", "inprocessing", "postprocessing"],
                         default=None)
    args = parser.parse_args()
    if args.model is None:
        args.model = prompt_model_choice()
    if args.stage is None:
        args.stage = prompt_stage_choice()

    shap_path = RESULTS_DIR / "explain_shap" / f"{args.model}_{args.stage}_examples.json"
    try:
        shap_data = load_json(shap_path)
    except FileNotFoundError:
        raise SystemExit(
            f"{shap_path} not found -- run "
            f"`python 04_explain_shap.py --model {args.model} --stage {args.stage}` first."
        )

    examples = []
    for ex in shap_data["examples"]:
        explanation = explain_prediction(ex["feature_contributions"], ex["predicted_label"])
        examples.append({
            "index": ex["index"],
            "true_label": ex["true_label"],
            "race": ex["race"],
            "predicted_proba": ex["predicted_proba"],
            **explanation,
        })

    save_json(
        {"model": args.model, "stage": args.stage, "examples": examples},
        RESULTS_DIR / "explain_argumentation" / f"{args.model}_{args.stage}_examples.json",
    )
    print(f"[{args.model}/{args.stage}] Saved argumentation explanations for {len(examples)} examples "
          f"to results/explain_argumentation/")


if __name__ == "__main__":
    main()
