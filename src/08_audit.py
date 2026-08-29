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


def summarize_explainability(shap_data, argumentation_data) -> str:
    if shap_data is None or argumentation_data is None:
        return "Not run."
    n = len(shap_data["examples"])
    n_justified = [len(e["justified_arguments"]) for e in argumentation_data["examples"]]
    return (
        f"{n} example predictions explained both ways: SHAP gives continuous per-feature "
        f"attributions; the Dung grounded-semantics module gives a binary justified/defeated "
        f"split (avg {sum(n_justified) / len(n_justified):.1f} justified arguments per example)."
    )


def summarize_robustness(data) -> str:
    if data is None:
        return "Not run."
    eps = data["epsilons"][-1]
    b_clean = data["baseline"]["clean"]["overall_accuracy"]
    b_adv = data["baseline"]["under_attack"][-1]["overall_accuracy"]
    m_clean = data["mitigated"]["clean"]["overall_accuracy"]
    m_adv = data["mitigated"]["under_attack"][-1]["overall_accuracy"]
    b_eq_clean = data["baseline"]["clean"]["equalized_odds_difference"]
    b_eq_adv = data["baseline"]["under_attack"][-1]["equalized_odds_difference"]
    return (
        f"At FGSM epsilon={eps}: baseline accuracy {b_clean:.3f} -> {b_adv:.3f} "
        f"(equalized-odds diff {b_eq_clean:.3f} -> {b_eq_adv:.3f}); "
        f"mitigated accuracy {m_clean:.3f} -> {m_adv:.3f}."
    )


def summarize_privacy(data) -> str:
    if data is None:
        return "Not run."
    lines = [f"epsilon={r['epsilon']}: accuracy={r['overall_accuracy']:.3f}, "
             f"equalized-odds diff={r['equalized_odds_difference']:.3f}" for r in data["runs"]]
    return "DP LogisticRegression across privacy budgets -- " + "; ".join(lines) + "."


def build_altai_summary(model: str) -> dict:
    fairness_data = try_load(RESULTS_DIR / "fairness" / f"{model}.json")
    shap_data = try_load(RESULTS_DIR / "explain_shap" / f"{model}_examples.json")
    arg_data = try_load(RESULTS_DIR / "explain_argumentation" / f"{model}_examples.json")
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
                "finding": summarize_privacy(privacy_data),
            },
            "4_transparency": {
                "pipeline_stage": "04_explain_shap.py, 05_explain_argumentation.py",
                "finding": summarize_explainability(shap_data, arg_data),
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
            "Three mitigation methods (one per AEQUITAS Fair-by-Design category: "
            "pre/in/post-processing) are compared in 03_fairness.py, but only the "
            "in-processing model is carried forward into the robustness and privacy "
            "stages -- extending those to all three was scoped out given the timeframe.",
            "Robustness evaluation of the fairness-mitigated model uses a linear substitute "
            "for gradient computation (ExponentiatedGradient has no single differentiable "
            "decision function); degradation is still measured on the real mitigated model.",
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
