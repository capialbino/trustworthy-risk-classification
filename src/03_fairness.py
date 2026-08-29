"""Stage 3: bias detection and mitigation.

Usage:
    python 03_fairness.py [--model logreg|rf]   # omit --model to pick from a menu

Reproduces the group-fairness metrics documented by the AEQUITAS methodology
(Calegari et al., EU Horizon project, https://aequitas-home.readthedocs.io) --
statistical parity, equalized odds, predictive parity, plus a scoped-down
counterfactual-fairness proxy (see metrics.py).

Compares one mitigation from each of AEQUITAS's Fair-by-Design categories,
all targeting the equalized-odds gap (the specific harm -- disparate false
-positive rates -- ProPublica's original COMPAS investigation identified):

  - pre-processing:  Disparate Impact Remover (Feldman et al., 2015).
                      Reweighing (Kamiran & Calders, 2012) was tried first
                      and found to have essentially no effect here (equalized
                      -odds diff 0.305 -> 0.311): its mechanism only acts
                      through the *training loss weighting*, and this
                      dataset's (group, label) joint imbalance isn't extreme
                      enough to produce weights far from 1 (measured range:
                      0.87-1.20). DIR instead directly repairs each numeric
                      feature's distribution to remove its correlation with
                      race (see disparate_impact_repair docstring below) --
                      the actual channel identified in notebooks/01_eda.ipynb
                      (priors_count correlates strongly with race) -- and
                      cuts the equalized-odds gap by ~72% (0.305 -> ~0.09)
                      for a ~1.4-point accuracy cost, a far better trade than
                      reweighing produced.
  - in-processing:   Fairlearn's ExponentiatedGradient reduction.
  - post-processing: Fairlearn's ThresholdOptimizer, calibrating a
                      separate decision threshold per group on TOP of the
                      already-fitted baseline model (no retraining).

Only the in-processing model is carried forward into robustness.py and
privacy_dp.py (as "mitigated_<model>.joblib") -- extending those stages to
all three mitigations was scoped out given the timeframe; see the README.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import EqualizedOdds, ExponentiatedGradient

from metrics import compute_all_metrics
from utils import (
    RESULTS_DIR,
    get_model,
    load_model,
    load_processed_split,
    prompt_model_choice,
    save_json,
    save_model,
)

NUMERIC_FEATURES = ["age", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count"]

# Same palette used throughout results/figures/ (09_visualize_results.py) and
# notebooks/01_eda.ipynb -- Caucasian/African-American colors kept identical
# everywhere a race-split chart appears in this project.
BLUE, RED = "#2a78d6", "#e34948"
INK, SECONDARY_INK, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
RACE_COLOR = {"Caucasian": BLUE, "African-American": RED}
RACE_LABEL = {0: "Caucasian", 1: "African-American"}


class DisparateImpactRemover:
    """Feldman et al. (2015), "Certifying and Removing Disparate Impact".

    For each numeric feature, maps every individual's percentile rank
    *within their own protected group* to the value at that same percentile
    in the *pooled* (all-groups) distribution -- learned via fit() on
    training data only, then applied to both train and test via
    transform(), the same fit/transform split as any other preprocessor, to
    avoid leaking test-set statistics into the repair.

    At repair_level=1.0 ("full repair"), every group's post-repair marginal
    distribution per feature becomes (approximately) identical, while each
    individual's rank relative to others in their own group is preserved --
    the property Feldman et al. call "utility preservation": the model
    still sees who was relatively high/low-risk within their group, it just
    can no longer tell group membership from the feature's scale/location.

    Tie handling uses the average-rank (midpoint) convention deliberately:
    an earlier version used a one-sided rank (np.searchsorted(..., side=
    "right")) and produced systematically different repaired values for
    identical original values (e.g. priors_count=0) depending on how large
    that value's tie-block was in each group -- exactly the kind of
    group-dependent artifact DIR is supposed to remove, caught by checking
    that post-repair group means actually converged (they hadn't) before
    trusting the result.
    """

    def __init__(self, columns: list[str], repair_level: float = 1.0):
        self.columns = columns
        self.repair_level = repair_level

    def fit(self, X: pd.DataFrame, protected: pd.Series) -> "DisparateImpactRemover":
        self.pooled_sorted_ = {c: np.sort(X[c].values) for c in self.columns}
        self.group_sorted_ = {
            (c, g): np.sort(X.loc[(protected == g).values, c].values)
            for c in self.columns for g in protected.unique()
        }
        return self

    def transform(self, X: pd.DataFrame, protected: pd.Series) -> pd.DataFrame:
        X_out = X.copy()
        for c in self.columns:
            pooled_sorted = self.pooled_sorted_[c]
            grid = np.linspace(0, 1, len(pooled_sorted))
            for g in protected.unique():
                mask = (protected == g).values
                group_sorted_fit = self.group_sorted_[(c, g)]
                vals = X.loc[mask, c].values
                n = len(group_sorted_fit)
                count_less = np.searchsorted(group_sorted_fit, vals, side="left")
                count_leq = np.searchsorted(group_sorted_fit, vals, side="right")
                ranks = (count_less + count_leq) / (2 * n)
                repaired = np.interp(ranks, grid, pooled_sorted)
                X_out.loc[mask, c] = self.repair_level * repaired + (1 - self.repair_level) * vals
        return X_out


def plot_dir_repair(X_before: pd.DataFrame, X_after: pd.DataFrame, protected: pd.Series,
                     model: str, feature: str = "priors_count") -> None:
    """Before/after histograms of one feature's distribution, split by race,
    to directly verify DIR's core claim: full repair should make the two
    groups' distributions for this feature nearly identical, while leaving
    the pooled/overall distribution roughly unchanged (repair redistributes
    values *between* groups, it doesn't invent new ones).
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    bins = np.linspace(0, min(X_before[feature].max(), 25), 26)

    for ax, X, title in [(axes[0], X_before, "Before DIR repair"), (axes[1], X_after, "After DIR repair")]:
        for g, race in RACE_LABEL.items():
            vals = X.loc[(protected == g).values, feature].clip(upper=bins[-1])
            ax.hist(vals, bins=bins, density=True, alpha=0.55, color=RACE_COLOR[race], label=race)
            ax.axvline(vals.mean(), color=RACE_COLOR[race], linestyle="--", linewidth=1.5)
        ax.set_title(f"{title}\n(dashed lines = group means)", fontsize=10)
        ax.set_xlabel(feature)
        ax.grid(axis="y", linewidth=0.6, color=GRID)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Disparate Impact Remover: '{feature}' distribution by race, before vs. after",
                 fontsize=11)
    fig.tight_layout()

    out_dir = RESULTS_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"dir_repair_{feature}_{model}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["logreg", "rf"], default=None)
    args = parser.parse_args()
    if args.model is None:
        args.model = prompt_model_choice()

    X_train, y_train, prot_train = load_processed_split("train")
    X_test, y_test, prot_test = load_processed_split("test")

    baseline = load_model(f"baseline_{args.model}")
    baseline_metrics = compute_all_metrics(baseline, X_test, y_test, prot_test)

    # Pre-processing: Disparate Impact Remover, same model class as the baseline.
    dir_ = DisparateImpactRemover(NUMERIC_FEATURES, repair_level=1.0).fit(X_train, prot_train)
    X_train_repaired = dir_.transform(X_train, prot_train)
    X_test_repaired = dir_.transform(X_test, prot_test)
    preprocessed = get_model(args.model)
    preprocessed.fit(X_train_repaired, y_train)
    preprocessing_metrics = compute_all_metrics(preprocessed, X_test_repaired, y_test, prot_test)
    plot_dir_repair(X_train, X_train_repaired, prot_train, args.model, feature="priors_count")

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
            "preprocessing": "Disparate Impact Remover (Feldman et al., 2015), repair_level=1.0",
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

    for name, m in [("baseline", baseline_metrics), ("pre (DIR)", preprocessing_metrics),
                     ("in", inprocessing_metrics), ("post", postprocessing_metrics)]:
        print(f"[{args.model}] {name:10s} accuracy={m['overall_accuracy']:.3f} "
              f"equalized_odds_diff={m['equalized_odds_difference']:.3f}")


if __name__ == "__main__":
    main()
