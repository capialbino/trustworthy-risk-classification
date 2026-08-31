"""Stage 7: aggregate every pillar's results into an ALTAI-style summary.

Usage:
    python 08_audit.py [--model logreg|rf]   # omit --model to pick from a menu

Reads the JSON outputs already written by the other stages and formats them
against the EU's Assessment List for Trustworthy AI (ALTAI) requirements
that this project actually touches. Purely a formatting/aggregation step --
no modeling happens here. Missing stage outputs are reported as "not run"
rather than failing, so this can be run against a partially-completed
pipeline while iterating.
"""

import argparse

from utils import RESULTS_DIR, load_json, prompt_model_choice, save_json


def try_load(path):
    try:
        return load_json(path)
    except FileNotFoundError:
        return None


def summarize_fairness(data) -> str:
    if data is None:
        return "Not run."
    b = data["baseline"]
    lines = [f"Baseline equalized-odds difference {b['equalized_odds_difference']:.3f} "
             f"(statistical parity diff {b['statistical_parity_difference']:.3f}, "
             f"predictive parity diff {b['predictive_parity_difference']:.3f}, accuracy "
             f"{b['overall_accuracy']:.3f})."]
    for key, method_desc in [("preprocessing", "Pre-processing (Disparate Impact Remover)"),
                              ("inprocessing", "In-processing (ExponentiatedGradient)"),
                              ("postprocessing", "Post-processing (ThresholdOptimizer)")]:
        m = data[key]
        lines.append(f"{method_desc}: equalized-odds diff {m['equalized_odds_difference']:.3f}, "
                     f"accuracy {m['overall_accuracy']:.3f}.")
    return " ".join(lines)


EXPLAIN_STAGES = ["baseline", "preprocessing", "inprocessing", "postprocessing"]


def summarize_explainability(model: str) -> str:
    available = []
    baseline_shap = baseline_arg = None
    for stage in EXPLAIN_STAGES:
        shap_data = try_load(RESULTS_DIR / "explain_shap" / f"{model}_{stage}_examples.json")
        arg_data = try_load(RESULTS_DIR / "explain_argumentation" / f"{model}_{stage}_examples.json")
        if shap_data is not None and arg_data is not None:
            available.append(stage)
        if stage == "baseline":
            baseline_shap, baseline_arg = shap_data, arg_data

    if not available:
        return "Not run."

    detail = ""
    if baseline_shap is not None and baseline_arg is not None:
        n = len(baseline_shap["examples"])
        n_justified = [len(e["justified_arguments"]) for e in baseline_arg["examples"]]
        detail = (
            f" {n} baseline example predictions explained both ways: SHAP gives continuous "
            f"per-feature attributions; the Dung grounded-semantics module gives a binary "
            f"justified/defeated split (avg {sum(n_justified) / len(n_justified):.1f} justified "
            f"arguments per example)."
        )

    return (
        f"Explanations available for {len(available)}/{len(EXPLAIN_STAGES)} fairness stages "
        f"({', '.join(available)}).{detail} Known limitation: the argumentation module's "
        f"justified-argument claim is not guaranteed to match the model's actual predicted "
        f"label -- grounded semantics resolves the strongest pairwise conflict, not the additive "
        f"sum the underlying classifier actually thresholds on (a concrete divergence was found "
        f"and verified under the pre-processing stage)."
    )


def summarize_robustness(data) -> str:
    if data is None:
        return "Not run."
    attack = data.get("attack", "adversarial attack")
    eps = data["epsilons"][-1]

    lines = []
    for stage in EXPLAIN_STAGES:
        if stage not in data:
            continue
        clean_acc = data[stage]["clean"]["overall_accuracy"]
        adv_acc = data[stage]["under_attack"][-1]["overall_accuracy"]
        clean_eq = data[stage]["clean"]["equalized_odds_difference"]
        adv_eq = data[stage]["under_attack"][-1]["equalized_odds_difference"]
        lines.append(
            f"{stage}: accuracy {clean_acc:.3f} -> {adv_acc:.3f}, "
            f"equalized-odds {clean_eq:.3f} -> {adv_eq:.3f}"
        )
    summary = f"Under {attack} at epsilon={eps}: " + "; ".join(lines) + "."

    if "postprocessing" in data and "baseline" in data:
        post_adv_eq = data["postprocessing"]["under_attack"][-1]["equalized_odds_difference"]
        base_adv_eq = data["baseline"]["under_attack"][-1]["equalized_odds_difference"]
        if post_adv_eq > base_adv_eq:
            summary += (
                f" Notably, post-processing's equalized-odds gap under attack ({post_adv_eq:.3f}) "
                f"exceeds the unmitigated baseline's own under-attack gap ({base_adv_eq:.3f}) -- a "
                f"fairness gain measured on clean data that does not survive adversarial "
                f"perturbation."
            )
    return summary


def summarize_privacy(data, model: str) -> str:
    if data is None:
        return "Not run."
    model_label = "DP RandomForest" if model == "rf" else "DP LogisticRegression"
    lines = [f"epsilon={r['epsilon']}: accuracy={r['overall_accuracy']:.3f}, "
             f"equalized-odds diff={r['equalized_odds_difference']:.3f}" for r in data["runs"]]
    return f"{model_label} across privacy budgets -- " + "; ".join(lines) + "."


def build_altai_summary(model: str) -> dict:
    fairness_data = try_load(RESULTS_DIR / "fairness" / f"{model}.json")
    robustness_data = try_load(RESULTS_DIR / "robustness" / f"{model}.json")
    privacy_data = try_load(RESULTS_DIR / "privacy" / f"{model}.json")

    return {
        "model": model,
        "altai_requirements": {
            "2_technical_robustness_and_safety": {
                "pipeline_stage": "06_robustness.py",
                "finding": summarize_robustness(robustness_data),
            },
            "3_privacy_and_data_governance": {
                "pipeline_stage": "07_privacy_dp.py",
                "finding": summarize_privacy(privacy_data, model),
            },
            "4_transparency": {
                "pipeline_stage": "04_explain_shap.py, 05_explain_argumentation.py",
                "finding": summarize_explainability(model),
            },
            "5_diversity_non_discrimination_and_fairness": {
                "pipeline_stage": "03_fairness.py",
                "finding": summarize_fairness(fairness_data),
            },
            "7_accountability": {
                "pipeline_stage": "all stages",
                "finding": (
                    "Every stage is an independently re-runnable script with metrics/models "
                    "persisted to results/ and models/, so any reported number can be "
                    "reproduced or re-audited from a checked-out commit."
                ),
            },
        },
        "limitations": [
            "Counterfactual fairness uses a nearest-neighbor matched-pair proxy, not a "
            "causal model (out of scope for the project timeframe).",
            "Explainability (04/05) and robustness (06) are evaluated against all 4 fairness "
            "stages (baseline plus the 3 mitigations); privacy (07) trains its own "
            "differentially private models independently and is not evaluated on top of the "
            "fairness-mitigated models -- combining DP training with a fairness mitigation "
            "was scoped out given the timeframe.",
            "In-processing's substitute/transfer setup (explainability and robustness) uses "
            "ExponentiatedGradient's highest-weighted mixture component, an approximation of "
            "the real mixture; post-processing's substitute is the exact baseline model itself "
            "(ThresholdOptimizer with prefit=True never retrains it), so that one is not an "
            "approximation. Degradation/attributions are still evaluated against the real "
            "stage model's own predictions in both cases.",
            "Only the African-American / Caucasian subgroup split is evaluated; other race "
            "categories in the raw COMPAS data were excluded to match the standard binary "
            "comparison used across the fairness literature on this dataset.",
        ],
    }


def render_markdown(summary: dict) -> str:
    lines = [f"# ALTAI-style audit summary -- model: {summary['model']}\n"]
    for key, req in summary["altai_requirements"].items():
        title = key.split("_", 1)[1].replace("_", " ").title()
        lines.append(f"## {key.split('_', 1)[0]}. {title}")
        lines.append(f"*Pipeline stage(s): {req['pipeline_stage']}*\n")
        lines.append(f"{req['finding']}\n")
    lines.append("## Known limitations")
    for limitation in summary["limitations"]:
        lines.append(f"- {limitation}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg", "rf"], default=None)
    args = parser.parse_args()
    if args.model is None:
        args.model = prompt_model_choice()

    summary = build_altai_summary(args.model)
    save_json(summary, RESULTS_DIR / "audit" / f"{args.model}_altai_summary.json")

    markdown_path = RESULTS_DIR / "audit" / f"{args.model}_altai_summary.md"
    markdown_path.write_text(render_markdown(summary))

    print(f"Wrote ALTAI summary to {markdown_path}")


if __name__ == "__main__":
    main()
