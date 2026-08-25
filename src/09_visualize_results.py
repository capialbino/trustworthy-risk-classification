"""Stage 9: render every stage's results as a small set of comparison charts,
plus a single static HTML page tying them together.

Usage:
    python 09_visualize_results.py [--model logreg]

Reads whatever JSON is already in results/<stage>/ (stages that haven't
been run yet are skipped, with a note in the HTML page) and writes PNGs to
results/figures/ plus results/figures/summary.html. Open that file in a
browser for an at-a-glance view of all four pillars together.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils import RESULTS_DIR, load_json

# Colors from the project's validated categorical palette (light mode):
# fixed roles, reused consistently across every figure so "blue" always
# means the same series everywhere in the report.
BLUE = "#2a78d6"    # baseline model (every chart)
ORANGE = "#eb6834"  # in-processing / "mitigated" model (fairness, robustness, privacy charts)
AQUA = "#1baf7a"    # pre-processing model (fairness chart) / DP model (privacy chart) -- never both at once
YELLOW = "#eda100"  # post-processing model (fairness chart only)
RED = "#e34948"      # diverging pole (HIGH_RISK / defeated)
INK = "#0b0b0b"
SECONDARY_INK = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": SECONDARY_INK,
    "text.color": INK,
    "xtick.color": SECONDARY_INK,
    "ytick.color": SECONDARY_INK,
    "grid.color": GRID,
    "font.size": 10,
    "font.family": "sans-serif",
})

FIGURES_DIR = RESULTS_DIR / "figures"


def try_load(path):
    try:
        return load_json(path)
    except FileNotFoundError:
        return None


def savefig(fig, name: str) -> str:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return name


def bar_with_labels(ax, x, values, color, width, offset, label):
    positions = np.arange(len(x)) + offset
    bars = ax.bar(positions, values, width=width, color=color, label=label)
    for rect, v in zip(bars, values):
        ax.text(rect.get_x() + rect.get_width() / 2, v, f"{v:.2f}",
                 ha="center", va="bottom", fontsize=8, color=SECONDARY_INK)
    return positions


FAIRNESS_CONDITIONS = [
    ("baseline", "Baseline", BLUE),
    ("preprocessing", "Pre-processing\n(DIR)", AQUA),
    ("inprocessing", "In-processing\n(ExponentiatedGradient)", ORANGE),
    ("postprocessing", "Post-processing\n(ThresholdOptimizer)", YELLOW),
]


def fig_fairness_comparison(data) -> str | None:
    if data is None:
        return None
    metrics = [
        ("statistical_parity_difference", "Statistical\nparity diff"),
        ("equalized_odds_difference", "Equalized\nodds diff"),
        ("predictive_parity_difference", "Predictive\nparity diff"),
        ("counterfactual_matched_pair_gap", "Counterfactual\nmatched-pair gap"),
    ]
    labels = [m[1] for m in metrics]
    n_cond = len(FAIRNESS_CONDITIONS)
    width = 0.8 / n_cond
    offsets = [(-0.4 + width / 2 + i * width) for i in range(n_cond)]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for (key, label, color), offset in zip(FAIRNESS_CONDITIONS, offsets):
        vals = [data[key][m[0]] for m in metrics]
        bar_with_labels(ax, labels, vals, color, width, offset, label.replace("\n", " "))
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Disparity (lower is fairer)")
    ax.set_title("Fairness: baseline vs. one mitigation per AEQUITAS category")
    ax.grid(axis="y", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, 1.18), ncol=4)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    return savefig(fig, "fairness_metrics.png")


def fig_fairness_accuracy(data) -> str | None:
    if data is None:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    labels = [label for _, label, _ in FAIRNESS_CONDITIONS]
    vals = [data[key]["overall_accuracy"] for key, _, _ in FAIRNESS_CONDITIONS]
    colors = [color for _, _, color in FAIRNESS_CONDITIONS]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, color=colors, width=0.6)
    for rect, v in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v, f"{v:.2f}",
                 ha="center", va="bottom", fontsize=9, color=SECONDARY_INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy cost of each mitigation")
    ax.grid(axis="y", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    return savefig(fig, "fairness_accuracy.png")


def fig_robustness_curves(data) -> tuple[str, str] | None:
    if data is None:
        return None
    eps = [0.0] + data["epsilons"]
    base_acc = [data["baseline"]["clean"]["overall_accuracy"]] + \
        [r["overall_accuracy"] for r in data["baseline"]["under_attack"]]
    mit_acc = [data["mitigated"]["clean"]["overall_accuracy"]] + \
        [r["overall_accuracy"] for r in data["mitigated"]["under_attack"]]

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(eps, base_acc, marker="o", color=BLUE, linewidth=2, label="Baseline")
    ax.plot(eps, mit_acc, marker="o", color=ORANGE, linewidth=2, label="Mitigated")
    ax.set_xlabel("FGSM perturbation budget (epsilon)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Robustness: accuracy under adversarial perturbation")
    ax.grid(linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    acc_name = savefig(fig, "robustness_accuracy.png")

    base_eq = [data["baseline"]["clean"]["equalized_odds_difference"]] + \
        [r["equalized_odds_difference"] for r in data["baseline"]["under_attack"]]
    mit_eq = [data["mitigated"]["clean"]["equalized_odds_difference"]] + \
        [r["equalized_odds_difference"] for r in data["mitigated"]["under_attack"]]

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(eps, base_eq, marker="o", color=BLUE, linewidth=2, label="Baseline")
    ax.plot(eps, mit_eq, marker="o", color=ORANGE, linewidth=2, label="Mitigated")
    ax.set_xlabel("FGSM perturbation budget (epsilon)")
    ax.set_ylabel("Equalized-odds difference")
    ax.set_title("Robustness: fairness under adversarial perturbation")
    ax.grid(linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    eq_name = savefig(fig, "robustness_fairness.png")
    return acc_name, eq_name


def fig_privacy_curves(data, baseline_accuracy: float | None) -> tuple[str, str] | None:
    if data is None:
        return None
    eps = [r["epsilon"] for r in data["runs"]]
    acc = [r["overall_accuracy"] for r in data["runs"]]

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(eps, acc, marker="o", color=AQUA, linewidth=2, label="DP LogisticRegression")
    if baseline_accuracy is not None:
        ax.axhline(baseline_accuracy, color=BLUE, linestyle="--", linewidth=1.5,
                    label="Non-private baseline")
    ax.set_xscale("log")
    ax.set_xlabel("Privacy budget (epsilon, log scale) -- smaller = more private")
    ax.set_ylabel("Accuracy")
    ax.set_title("Privacy-utility trade-off")
    ax.grid(linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    utility_name = savefig(fig, "privacy_utility.png")

    group_names = list(data["runs"][0]["by_group"]["accuracy"].keys())
    fig, ax = plt.subplots(figsize=(5.5, 4))
    colors = [BLUE, RED]
    for group, color in zip(group_names, colors):
        vals = [r["by_group"]["accuracy"][group] for r in data["runs"]]
        ax.plot(eps, vals, marker="o", color=color, linewidth=2, label=group)
    ax.set_xscale("log")
    ax.set_xlabel("Privacy budget (epsilon, log scale) -- smaller = more private")
    ax.set_ylabel("Per-group accuracy")
    ax.set_title("Privacy: does DP noise hurt one subgroup more?")
    ax.grid(linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    subgroup_name = savefig(fig, "privacy_subgroup.png")
    return utility_name, subgroup_name


def fig_explanations_comparison(shap_data, arg_data, n=3) -> str | None:
    if shap_data is None or arg_data is None:
        return None
    n = min(n, len(shap_data["examples"]), len(arg_data["examples"]))
    fig, axes = plt.subplots(n, 2, figsize=(10, 3.2 * n))
    if n == 1:
        axes = axes.reshape(1, 2)

    for i in range(n):
        shap_ex = shap_data["examples"][i]
        arg_ex = arg_data["examples"][i]

        # Left: SHAP, top 6 by magnitude, diverging blue (toward class 0) / red (toward class 1)
        contribs = shap_ex["feature_contributions"][:6]
        feats = [c["feature"] for c in contribs][::-1]
        vals = [c["shap_value"] for c in contribs][::-1]
        colors = [RED if v > 0 else BLUE for v in vals]
        ax = axes[i, 0]
        ax.barh(feats, vals, color=colors)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_title(f"Example {i+1} ({shap_ex['race']}) -- SHAP", fontsize=9)
        ax.tick_params(labelsize=8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

        # Right: argumentation, justified (solid) vs defeated (hatched/faded), same claim coloring
        justified = arg_ex["justified_arguments"]
        defeated = arg_ex["defeated_arguments"]
        all_args = sorted(justified + defeated, key=lambda a: a["strength"])
        feats2 = [a["feature"] for a in all_args]
        strengths = [a["strength"] if a["claim"] == "HIGH_RISK" else -a["strength"] for a in all_args]
        colors2 = [RED if a["claim"] == "HIGH_RISK" else BLUE for a in all_args]
        alphas = [1.0 if a in justified else 0.25 for a in all_args]
        ax2 = axes[i, 1]
        bars = ax2.barh(feats2, strengths, color=colors2)
        for bar, a in zip(bars, alphas):
            bar.set_alpha(a)
        ax2.axvline(0, color=AXIS, linewidth=1)
        ax2.set_title(f"Example {i+1} ({arg_ex['race']}) -- Argumentation "
                       f"(faded = defeated)", fontsize=9)
        ax2.tick_params(labelsize=8)
        for spine in ("top", "right"):
            ax2.spines[spine].set_visible(False)

    fig.suptitle("SHAP vs. Dung grounded-semantics explanations, same predictions "
                  "(red = pushes toward HIGH_RISK, blue = toward LOW_RISK)", fontsize=10, y=1.0)
    fig.tight_layout()
    return savefig(fig, "explanations_comparison.png")


METRIC_TABLE_COLS = [
    ("overall_accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1"),
    ("roc_auc", "ROC AUC"),
]


def metrics_table_html(rows: list[tuple[str, dict]]) -> str:
    """rows: list of (row label, metrics dict as returned by compute_all_metrics)."""
    header = "<tr><th>Model</th>" + "".join(f"<th>{label}</th>" for _, label in METRIC_TABLE_COLS) + "</tr>"
    body = ""
    for row_label, m in rows:
        cells = "".join(f"<td>{m[key]:.3f}</td>" for key, _ in METRIC_TABLE_COLS)
        body += f"<tr><td>{row_label}</td>{cells}</tr>"
    return f"<table class='metrics'>{header}{body}</table>"


def render_html(model: str, figs: dict, fairness_data, robustness_data, privacy_data) -> str:
    def img(name, alt):
        if name is None:
            return "<p class='missing'>Not run yet.</p>"
        return f"<img src='{name}' alt='{alt}'>"

    headline = ""
    if fairness_data and robustness_data:
        b_eq = fairness_data["baseline"]["equalized_odds_difference"]
        m_eq = fairness_data["mitigated"]["equalized_odds_difference"]
        b_acc_drop = (robustness_data["baseline"]["clean"]["overall_accuracy"]
                      - robustness_data["baseline"]["under_attack"][-1]["overall_accuracy"])
        m_acc_drop = (robustness_data["mitigated"]["clean"]["overall_accuracy"]
                      - robustness_data["mitigated"]["under_attack"][-1]["overall_accuracy"])
        headline = (
            f"<p class='headline'>Mitigating fairness (equalized-odds difference "
            f"{b_eq:.3f} &rarr; {m_eq:.3f}) came with a robustness cost: under the "
            f"strongest adversarial perturbation tested, accuracy dropped "
            f"{b_acc_drop:.3f} for the baseline vs. {m_acc_drop:.3f} for the "
            f"mitigated model.</p>"
        )

    fairness_table = ""
    if fairness_data:
        fairness_table = metrics_table_html([
            (label, fairness_data[key]) for key, label, _ in FAIRNESS_CONDITIONS
        ])

    robustness_table = ""
    if robustness_data:
        eps = robustness_data["epsilons"][-1]
        robustness_table = metrics_table_html([
            ("Baseline, clean", robustness_data["baseline"]["clean"]),
            (f"Baseline, FGSM eps={eps}", robustness_data["baseline"]["under_attack"][-1]),
            ("Mitigated, clean", robustness_data["mitigated"]["clean"]),
            (f"Mitigated, FGSM eps={eps}", robustness_data["mitigated"]["under_attack"][-1]),
        ])

    privacy_table = ""
    if privacy_data:
        privacy_table = metrics_table_html([
            (f"epsilon={r['epsilon']}", r) for r in privacy_data["runs"]
        ])

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Trustworthy risk classification -- results ({model})</title>
<style>
  body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: #f9f9f7;
         color: {INK}; max-width: 1000px; margin: 2rem auto; padding: 0 1.5rem; line-height: 1.5; }}
  h1 {{ font-size: 1.5rem; }}
  h2 {{ font-size: 1.15rem; border-bottom: 1px solid {GRID}; padding-bottom: .3rem; margin-top: 2.5rem; }}
  h3 {{ font-size: .95rem; color: {SECONDARY_INK}; margin-top: 1.5rem; }}
  .headline {{ background: {SURFACE}; border: 1px solid {AXIS}; border-radius: 8px;
               padding: 1rem 1.2rem; font-size: 1rem; }}
  .caption {{ color: {SECONDARY_INK}; font-size: .9rem; }}
  .missing {{ color: {MUTED}; font-style: italic; }}
  img {{ max-width: 100%; border: 1px solid {GRID}; border-radius: 6px; margin: .5rem 0; }}
  .row {{ display: flex; gap: 1rem; flex-wrap: wrap; }}
  .row > div {{ flex: 1 1 300px; }}
  table.metrics {{ border-collapse: collapse; width: 100%; font-size: .88rem; margin: .5rem 0 1.5rem; }}
  table.metrics th, table.metrics td {{ text-align: right; padding: .4rem .6rem;
                                          border-bottom: 1px solid {GRID}; }}
  table.metrics th:first-child, table.metrics td:first-child {{ text-align: left; }}
  table.metrics th {{ color: {SECONDARY_INK}; font-weight: 600; }}
  table.metrics tr:hover {{ background: {SURFACE}; }}
</style>
</head>
<body>
<h1>Trustworthy risk classification -- results summary ({model})</h1>
<p class="caption">Generated by src/09_visualize_results.py from results/*.json. Re-run any
stage and re-run this script to refresh.</p>
{headline}

<h2>1-2. Baseline &amp; fairness</h2>
<div class="row">
  <div>{img(figs.get('fairness_metrics'), 'Fairness metrics: baseline vs mitigated')}</div>
  <div>{img(figs.get('fairness_accuracy'), 'Accuracy: baseline vs mitigated')}</div>
</div>
<h3>Classification metrics</h3>
{fairness_table or "<p class='missing'>Not run yet.</p>"}
<h3>Pre-processing (DIR): does the repair actually work?</h3>
{img(figs.get('dir_repair'), "priors_count distribution by race, before/after DIR repair")}

<h2>4. Explainability -- SHAP vs. Dung argumentation</h2>
{img(figs.get('explanations_comparison'), 'SHAP vs argumentation explanations')}

<h2>5. Robustness</h2>
<div class="row">
  <div>{img(figs.get('robustness_accuracy'), 'Accuracy under adversarial perturbation')}</div>
  <div>{img(figs.get('robustness_fairness'), 'Fairness under adversarial perturbation')}</div>
</div>
<h3>Classification metrics, clean vs. strongest perturbation tested</h3>
{robustness_table or "<p class='missing'>Not run yet.</p>"}

<h2>6. Privacy</h2>
<div class="row">
  <div>{img(figs.get('privacy_utility'), 'Privacy-utility trade-off')}</div>
  <div>{img(figs.get('privacy_subgroup'), 'Per-group accuracy across privacy budgets')}</div>
</div>
<h3>Classification metrics per privacy budget</h3>
{privacy_table or "<p class='missing'>Not run yet.</p>"}

<h2>7. ALTAI audit</h2>
<p class="caption">See results/audit/{model}_altai_summary.md for the full qualitative writeup.</p>

</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    args = parser.parse_args()
    model = args.model

    fairness_data = try_load(RESULTS_DIR / "fairness" / f"{model}.json")
    shap_data = try_load(RESULTS_DIR / "explain_shap" / f"{model}_examples.json")
    arg_data = try_load(RESULTS_DIR / "explain_argumentation" / f"{model}_examples.json")
    robustness_data = try_load(RESULTS_DIR / "robustness" / f"{model}.json")
    privacy_data = try_load(RESULTS_DIR / "privacy" / f"{model}.json")
    baseline_data = try_load(RESULTS_DIR / "baseline" / f"baseline_{model}.json")

    figs = {}
    figs["fairness_metrics"] = fig_fairness_comparison(fairness_data)
    figs["fairness_accuracy"] = fig_fairness_accuracy(fairness_data)
    # Produced directly by 03_fairness.py (not re-derived here) since that's
    # where the DIR transform actually runs; just picked up if present.
    dir_repair_path = FIGURES_DIR / "dir_repair_priors_count.png"
    figs["dir_repair"] = dir_repair_path.name if dir_repair_path.exists() else None
    figs["explanations_comparison"] = fig_explanations_comparison(shap_data, arg_data)

    robustness_figs = fig_robustness_curves(robustness_data)
    if robustness_figs:
        figs["robustness_accuracy"], figs["robustness_fairness"] = robustness_figs

    baseline_accuracy = baseline_data["test"]["accuracy"] if baseline_data else None
    privacy_figs = fig_privacy_curves(privacy_data, baseline_accuracy)
    if privacy_figs:
        figs["privacy_utility"], figs["privacy_subgroup"] = privacy_figs

    html = render_html(model, figs, fairness_data, robustness_data, privacy_data)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (FIGURES_DIR / "summary.html").write_text(html)

    print(f"Wrote {sum(1 for v in figs.values() if v)} figures and "
          f"{FIGURES_DIR / 'summary.html'}")


if __name__ == "__main__":
    main()
