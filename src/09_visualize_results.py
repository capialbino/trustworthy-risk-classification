"""Stage 9: render every stage's results as a small set of comparison charts,
plus a single static HTML page tying them together -- for every model that
has results, not just one, so logreg and rf sit side by side for direct
comparison (e.g. the fairness-vs-robustness relationship flips sign
between the two models -- easy to miss with two separate reports).

Usage:
    python 09_visualize_results.py [--models logreg rf]

Reads whatever JSON is already in results/<stage>/ per model (a model with
no results at all is skipped entirely; a model with partial results shows
"Not run yet" for the missing pieces) and writes PNGs to results/figures/
plus one combined results/figures/summary.html. Open that file in a
browser for an at-a-glance view of every pillar, for every model.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from utils import RESULTS_DIR, STAGE_CHOICES, STAGE_LABEL, load_json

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


def fig_fairness_comparison(data, model: str) -> str | None:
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
    return savefig(fig, f"fairness_metrics_{model}.png")


def fig_fairness_accuracy(data, model: str) -> str | None:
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
    return savefig(fig, f"fairness_accuracy_{model}.png")


def fig_robustness_curves(data, model: str) -> tuple[str, str] | None:
    if data is None:
        return None
    attack_name = data.get("attack", "FGSM")
    eps = [0.0] + data["epsilons"]
    conditions = [(k, l, c) for k, l, c in FAIRNESS_CONDITIONS if k in data]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for key, label, color in conditions:
        acc = [data[key]["clean"]["overall_accuracy"]] + \
            [r["overall_accuracy"] for r in data[key]["under_attack"]]
        ax.plot(eps, acc, marker="o", color=color, linewidth=2, label=label.replace("\n", " "))
    ax.set_xlabel(f"{attack_name} perturbation budget (epsilon)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Robustness: accuracy under adversarial perturbation")
    ax.grid(linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    acc_name = savefig(fig, f"robustness_accuracy_{model}.png")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for key, label, color in conditions:
        eq = [data[key]["clean"]["equalized_odds_difference"]] + \
            [r["equalized_odds_difference"] for r in data[key]["under_attack"]]
        ax.plot(eps, eq, marker="o", color=color, linewidth=2, label=label.replace("\n", " "))
    ax.set_xlabel(f"{attack_name} perturbation budget (epsilon)")
    ax.set_ylabel("Equalized-odds difference")
    ax.set_title("Robustness: fairness under adversarial perturbation")
    ax.grid(linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    eq_name = savefig(fig, f"robustness_fairness_{model}.png")
    return acc_name, eq_name


def fig_privacy_curves(data, baseline_accuracy: float | None, model: str) -> tuple[str, str] | None:
    if data is None:
        return None
    eps = [r["epsilon"] for r in data["runs"]]
    acc = [r["overall_accuracy"] for r in data["runs"]]

    dp_label = f"DP {'RandomForest' if model == 'rf' else 'LogisticRegression'}"
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(eps, acc, marker="o", color=AQUA, linewidth=2, label=dp_label)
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
    utility_name = savefig(fig, f"privacy_utility_{model}.png")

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
    subgroup_name = savefig(fig, f"privacy_subgroup_{model}.png")
    return utility_name, subgroup_name


def fig_explanations_comparison(shap_data, arg_data, model: str, stage: str, n=3) -> str | None:
    if shap_data is None or arg_data is None:
        return None
    n = min(n, len(shap_data["examples"]), len(arg_data["examples"]))
    fig, axes = plt.subplots(n, 2, figsize=(10, 3.2 * n))
    if n == 1:
        axes = axes.reshape(1, 2)

    for i in range(n):
        shap_ex = shap_data["examples"][i]
        arg_ex = arg_data["examples"][i]

        # base_value/shap_value are additive only in logit space (sigmoid is
        # nonlinear, so per-bar "probability contributions" would be
        # mathematically wrong -- see 09_visualize_results.py history).
        # Bars stay in logit units; the actual probabilities these resolve
        # to are shown as text instead, computed correctly (base rate via
        # sigmoid of the true base_value, final via the model's own
        # predict_proba -- not by summing bars).
        base_rate = 1 / (1 + np.exp(-shap_ex["base_value"]))
        prob_note = f"P(base)={base_rate:.0%} -> P(HIGH_RISK)={shap_ex['predicted_proba']:.0%}"

        # Left: SHAP, top 6 by magnitude, diverging blue (toward class 0) / red (toward class 1)
        contribs = shap_ex["feature_contributions"][:6]
        feats = [c["feature"] for c in contribs][::-1]
        vals = [c["shap_value"] for c in contribs][::-1]
        colors = [RED if v > 0 else BLUE for v in vals]
        ax = axes[i, 0]
        ax.barh(feats, vals, color=colors)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_title(f"Example {i+1} ({shap_ex['race']}) -- SHAP [{stage}] (logit units)\n{prob_note}", fontsize=9)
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
        ax2.set_title(f"Example {i+1} ({arg_ex['race']}) -- Argumentation [{stage}] "
                       f"(faded = defeated)\n{prob_note}", fontsize=9)
        ax2.tick_params(labelsize=8)
        for spine in ("top", "right"):
            ax2.spines[spine].set_visible(False)

    fig.suptitle("SHAP vs. Dung grounded-semantics explanations, same predictions "
                  "(red = pushes toward HIGH_RISK, blue = toward LOW_RISK)", fontsize=10, y=1.0)
    fig.tight_layout()
    return savefig(fig, f"explanations_comparison_{model}_{stage}.png")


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


def img(name, alt):
    if name is None:
        return "<p class='missing'>Not run yet.</p>"
    return f"<img src='{name}' alt='{alt}'>"


def model_headline(model: str, fairness_data, robustness_data) -> str:
    if not (fairness_data and robustness_data):
        return ""
    b_eq = fairness_data["baseline"]["equalized_odds_difference"]
    m_eq = fairness_data["mitigated"]["equalized_odds_difference"]
    b_acc_drop = (robustness_data["baseline"]["clean"]["overall_accuracy"]
                  - robustness_data["baseline"]["under_attack"][-1]["overall_accuracy"])
    m_acc_drop = (robustness_data["mitigated"]["clean"]["overall_accuracy"]
                  - robustness_data["mitigated"]["under_attack"][-1]["overall_accuracy"])
    cost_or_benefit = "came with a robustness cost" if m_acc_drop > b_acc_drop else "*improved* robustness"
    return (
        f"<p class='headline'><strong>{model}:</strong> mitigating fairness (equalized-odds "
        f"difference {b_eq:.3f} &rarr; {m_eq:.3f}) {cost_or_benefit}: under the strongest "
        f"adversarial perturbation tested, accuracy dropped {b_acc_drop:.3f} for the baseline "
        f"vs. {m_acc_drop:.3f} for the mitigated model.</p>"
    )


def cross_model_headline(model_data: dict) -> str:
    """Compares the fairness-vs-robustness relationship across models, when
    both have robustness data -- this is the single most report-worthy
    number the whole pipeline produces: whether mitigating fairness costs
    or buys robustness is NOT a fixed fact, it flips depending on model type.
    """
    have = {m: d for m, d in model_data.items() if d["fairness"] and d["robustness"]}
    if len(have) < 2:
        return ""
    drops = {}
    for m, d in have.items():
        b = d["robustness"]["baseline"]
        mit = d["robustness"]["mitigated"]
        b_drop = b["clean"]["overall_accuracy"] - b["under_attack"][-1]["overall_accuracy"]
        m_drop = mit["clean"]["overall_accuracy"] - mit["under_attack"][-1]["overall_accuracy"]
        drops[m] = (b_drop, m_drop)
    lines = "; ".join(
        f"<strong>{m}</strong>: baseline drop {b:.3f}, mitigated drop {mit:.3f} "
        f"({'mitigation is more fragile' if mit > b else 'mitigation is more robust'})"
        for m, (b, mit) in drops.items()
    )
    return (
        f"<p class='headline'>Cross-model finding: does fairness mitigation cost or buy "
        f"robustness? It depends on the model. {lines}.</p>"
    )


def render_model_section(model: str, figs: dict, fairness_data, robustness_data, privacy_data) -> str:
    fairness_table = ""
    if fairness_data:
        fairness_table = metrics_table_html([
            (label, fairness_data[key]) for key, label, _ in FAIRNESS_CONDITIONS
        ])

    robustness_table = ""
    if robustness_data:
        eps = robustness_data["epsilons"][-1]
        attack = robustness_data.get("attack", "attack")
        note = ""
        if robustness_data.get("test_subsample_size"):
            note = (f" <span class='caption'>({attack}, {robustness_data['test_subsample_size']}"
                     f"-row subsample -- not the full test set, see 06_robustness.py)</span>")
        rows = []
        for key, label, _ in FAIRNESS_CONDITIONS:
            if key not in robustness_data:
                continue
            clean_label = label.replace("\n", " ")
            rows.append((f"{clean_label}, clean", robustness_data[key]["clean"]))
            rows.append((f"{clean_label}, {attack} eps={eps}", robustness_data[key]["under_attack"][-1]))
        robustness_table = metrics_table_html(rows) + note

    privacy_table = ""
    if privacy_data:
        privacy_table = metrics_table_html([
            (f"epsilon={r['epsilon']}", r) for r in privacy_data["runs"]
        ])

    return f"""
<section class="model-section" data-model="{model}">
<h2 id="{model}">{model}</h2>
{model_headline(model, fairness_data, robustness_data)}

<h3>Fairness</h3>
<div class="row">
  <div>{img(figs.get('fairness_metrics'), 'Fairness metrics: baseline vs mitigated')}</div>
  <div>{img(figs.get('fairness_accuracy'), 'Accuracy: baseline vs mitigated')}</div>
</div>
{fairness_table or "<p class='missing'>Not run yet.</p>"}
<p class="caption">Pre-processing (DIR) -- does the repair actually work?</p>
{img(figs.get('dir_repair'), "priors_count distribution by race, before/after DIR repair")}

<h3>Explainability -- SHAP vs. Dung argumentation</h3>
{"".join(
    f"<div class='stage-fig' data-stage='{stage}'>"
    f"{img(figs.get('explanations_comparison', {}).get(stage), f'SHAP vs argumentation explanations ({stage})')}"
    f"</div>"
    for stage in STAGE_CHOICES
)}

<h3>Robustness</h3>
<div class="row">
  <div>{img(figs.get('robustness_accuracy'), 'Accuracy under adversarial perturbation')}</div>
  <div>{img(figs.get('robustness_fairness'), 'Fairness under adversarial perturbation')}</div>
</div>
{robustness_table or "<p class='missing'>Not run yet.</p>"}

<h3>Privacy</h3>
<div class="row">
  <div>{img(figs.get('privacy_utility'), 'Privacy-utility trade-off')}</div>
  <div>{img(figs.get('privacy_subgroup'), 'Per-group accuracy across privacy budgets')}</div>
</div>
{privacy_table or "<p class='missing'>Not run yet.</p>"}

<h3>ALTAI audit</h3>
<p class="caption">See results/audit/{model}_altai_summary.md for the full qualitative writeup.</p>
</section>
"""


def render_html(model_data: dict) -> str:
    sections = "".join(
        render_model_section(m, d["figs"], d["fairness"], d["robustness"], d["privacy"])
        for m, d in model_data.items()
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Trustworthy risk classification -- results</title>
<style>
  body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: #f9f9f7;
         color: {INK}; max-width: 1000px; margin: 2rem auto; padding: 0 1.5rem; line-height: 1.5; }}
  h1 {{ font-size: 1.5rem; }}
  h2 {{ font-size: 1.4rem; border-bottom: 2px solid {AXIS}; padding-bottom: .4rem; margin-top: 3.5rem;
        text-transform: uppercase; letter-spacing: .04em; }}
  h3 {{ font-size: 1.05rem; color: {INK}; border-bottom: 1px solid {GRID}; padding-bottom: .3rem;
        margin-top: 2rem; }}
  .headline {{ background: {SURFACE}; border: 1px solid {AXIS}; border-radius: 8px;
               padding: 1rem 1.2rem; font-size: .95rem; }}
  .caption {{ color: {SECONDARY_INK}; font-size: .85rem; }}
  .missing {{ color: {MUTED}; font-style: italic; }}
  img {{ max-width: 100%; border: 1px solid {GRID}; border-radius: 6px; margin: .5rem 0; }}
  .row {{ display: flex; gap: 1rem; flex-wrap: wrap; }}
  .row > div {{ flex: 1 1 300px; }}
  table.metrics {{ border-collapse: collapse; width: 100%; font-size: .85rem; margin: .5rem 0 1.5rem; }}
  table.metrics th, table.metrics td {{ text-align: right; padding: .4rem .6rem;
                                          border-bottom: 1px solid {GRID}; }}
  table.metrics th:first-child, table.metrics td:first-child {{ text-align: left; }}
  table.metrics th {{ color: {SECONDARY_INK}; font-weight: 600; }}
  table.metrics tr:hover {{ background: {SURFACE}; }}
  nav {{ position: sticky; top: 0; background: #f9f9f7; padding: .6rem 0; font-size: .95rem;
        display: flex; align-items: center; gap: .6rem; }}
  nav select {{ font-size: .95rem; padding: .3rem .5rem; border: 1px solid {AXIS}; border-radius: 6px;
               background: {SURFACE}; color: {INK}; }}
</style>
</head>
<body>
<h1>Trustworthy risk classification -- results summary</h1>
<p class="caption">Generated by src/09_visualize_results.py from results/*.json for every model
with results available. Re-run any stage and re-run this script to refresh.</p>
<nav>
  <label for="model-select">Modello:</label>
  <select id="model-select" onchange="showModel(this.value)">
    {"".join(f'<option value="{m}">{m}</option>' for m in model_data)}
    <option value="all">confronta entrambi</option>
  </select>
  <label for="stage-select">Spiegazioni (SHAP/argomentazione):</label>
  <select id="stage-select" onchange="showStage(this.value)">
    {"".join(f'<option value="{s}">{STAGE_LABEL[s]}</option>' for s in STAGE_CHOICES)}
  </select>
</nav>
<p class="caption">Il menu "Modello" mostra/nasconde intere sezioni; il menu "Spiegazioni" cambia
solo il grafico SHAP/argomentazione (baseline vs. le 3 mitigazioni di 03_fairness.py) dentro ogni
sezione -- fairness/robustness/privacy restano sempre a confronto su tutti gli stage nelle tabelle.</p>
{cross_model_headline(model_data)}
{sections}
<script>
function showModel(sel) {{
  document.querySelectorAll('.model-section').forEach(function(s) {{
    s.style.display = (sel === 'all' || s.dataset.model === sel) ? '' : 'none';
  }});
}}
function showStage(sel) {{
  document.querySelectorAll('.stage-fig').forEach(function(s) {{
    s.style.display = (s.dataset.stage === sel) ? '' : 'none';
  }});
}}
showModel(document.getElementById('model-select').value);
showStage(document.getElementById('stage-select').value);
</script>
</body>
</html>
"""


def load_model_data(model: str) -> dict:
    fairness_data = try_load(RESULTS_DIR / "fairness" / f"{model}.json")
    robustness_data = try_load(RESULTS_DIR / "robustness" / f"{model}.json")
    privacy_data = try_load(RESULTS_DIR / "privacy" / f"{model}.json")
    baseline_data = try_load(RESULTS_DIR / "baseline" / f"baseline_{model}.json")

    figs = {}
    figs["fairness_metrics"] = fig_fairness_comparison(fairness_data, model)
    figs["fairness_accuracy"] = fig_fairness_accuracy(fairness_data, model)
    # Produced directly by 03_fairness.py (not re-derived here) since that's
    # where the DIR transform actually runs; just picked up if present.
    dir_repair_path = FIGURES_DIR / f"dir_repair_priors_count_{model}.png"
    figs["dir_repair"] = dir_repair_path.name if dir_repair_path.exists() else None

    # One explanations figure per fairness stage (baseline + 3 mitigations),
    # so the report can show whether a mitigation actually changes which
    # feature SHAP/argumentation credit, not just the group-fairness numbers.
    figs["explanations_comparison"] = {}
    for stage in STAGE_CHOICES:
        shap_data = try_load(RESULTS_DIR / "explain_shap" / f"{model}_{stage}_examples.json")
        arg_data = try_load(RESULTS_DIR / "explain_argumentation" / f"{model}_{stage}_examples.json")
        figs["explanations_comparison"][stage] = fig_explanations_comparison(shap_data, arg_data, model, stage)

    robustness_figs = fig_robustness_curves(robustness_data, model)
    if robustness_figs:
        figs["robustness_accuracy"], figs["robustness_fairness"] = robustness_figs

    baseline_accuracy = baseline_data["test"]["accuracy"] if baseline_data else None
    privacy_figs = fig_privacy_curves(privacy_data, baseline_accuracy, model)
    if privacy_figs:
        figs["privacy_utility"], figs["privacy_subgroup"] = privacy_figs

    return {"figs": figs, "fairness": fairness_data, "robustness": robustness_data, "privacy": privacy_data}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=["logreg", "rf"], default=["logreg", "rf"],
                         help="Which models to include in the combined summary page.")
    args = parser.parse_args()

    model_data = {}
    for model in args.models:
        data = load_model_data(model)
        if any([data["fairness"], data["robustness"], data["privacy"]]):
            model_data[model] = data

    html = render_html(model_data)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / "summary.html"
    out_path.write_text(html)

    n_figs = sum(1 for d in model_data.values() for v in d["figs"].values() if v)
    print(f"Wrote {n_figs} figures for {list(model_data)} and {out_path}")


if __name__ == "__main__":
    main()
