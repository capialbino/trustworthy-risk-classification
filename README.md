# Trustworthy Risk Classification

A COMPAS recidivism-risk classifier evaluated jointly across four
trustworthy-AI dimensions -- **fairness**, **explainability**,
**robustness**, and **privacy** -- to show how an intervention on one
dimension moves the others.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline

Each stage is an independent, numbered script (run from `src/`) that reads
what it needs from `data/processed/` or `models/` and writes its own JSON
(and, for explainability/visualization, plots) to `results/<stage>/`. The
numbering is execution order -- run them in order the first time; after
that, any single stage can be re-run on its own. `utils.py` and
`metrics.py` are shared library code, not pipeline stages, so they aren't
numbered and are never run directly.

```bash
cd src
python 01_data_prep.py               # downloads + cleans COMPAS, writes train/test splits
python 02_train_baseline.py          # unconstrained LogisticRegression
python 03_fairness.py                # bias metrics + ExponentiatedGradient mitigation
python 04_explain_shap.py            # SHAP LinearExplainer on 5 example predictions
python 05_explain_argumentation.py   # Dung grounded-semantics explanations, same 5 examples
python 06_robustness.py              # ART FGSM evasion, baseline vs mitigated
python 07_privacy_dp.py              # diffprivlib DP LogisticRegression across epsilons
python 08_audit.py                   # aggregates everything into an ALTAI-style summary
python 09_visualize_results.py       # renders every stage's results as charts + one HTML page
```

All scripts take `--model {logreg,rf}` where applicable (`logreg` is the
default and the only one fully wired through every pillar; see
"Scope and known limitations" below).

**To see everything at a glance:** open `results/figures/summary.html` in a
browser after running stage 9 -- it embeds every chart plus the key
cross-pillar number, pulled live from that run's JSON (not hardcoded).

## Repo layout

```
data/raw/            downloaded COMPAS csv (gitignored, re-fetched by 01_data_prep.py)
data/processed/      train/test splits + prep_summary.json (gitignored, regenerated)
models/              fitted models as .joblib (gitignored, regenerated)
src/                 numbered pipeline stages (01-09) + utils.py, metrics.py (shared, unnumbered)
results/<stage>/     JSON metrics per stage; results/figures/ has the PNGs + summary.html from stage 9
reports/             written report
```

## Dataset

[ProPublica's COMPAS two-year recidivism dataset](https://github.com/propublica/compas-analysis),
filtered with ProPublica's own rules (charge within 30 days of arrest,
excludes unresolved recidivism flags and ordinary traffic charges).
Restricted to African-American / Caucasian defendants -- the standard
binary split used throughout the fairness literature on this dataset.
`race` is kept only as the protected attribute for group metrics, never as
a model input (see `src/01_data_prep.py`). UCI Adult/Census is a planned
stretch addition if time allows, using the same pipeline shape.

## Fairness methodology note

The bias metrics (statistical parity, equalized odds, predictive parity,
counterfactual fairness) reproduce the methodology documented by the
[AEQUITAS EU project](https://aequitas-home.readthedocs.io) (Calegari et
al.). AEQUITAS itself ships no installable library -- it's a
methodology/platform, not a PyPI package -- so these are computed by hand
in `src/metrics.py` (shared by the fairness, robustness, and privacy
stages) using [Fairlearn](https://fairlearn.org) as the metric-computation
backend. **This is unrelated to the PyPI package literally named
`aequitas`** (dssg/aequitas, University of Chicago) -- that is a different
project and is not used here.

If you're describing this to someone (a professor, a report reader): say
you're **following the AEQUITAS methodology** (its documented detection
metrics, and its fair-by-design mitigation categories of pre/in/post
-processing), not "using the AEQUITAS toolkit" -- the latter implies
software that doesn't exist to install. All three Fair-by-Design
categories are implemented and compared in `03_fairness.py`: reweighing
(pre), `ExponentiatedGradient` (in), `ThresholdOptimizer` (post) -- see
"Key results" below for how they compare.

## Scope and known limitations

Flagged up front rather than silently cut:

- **Counterfactual fairness** uses a nearest-neighbor matched-pair proxy
  (compare each individual's prediction to their nearest neighbor in the
  other racial group, on the non-protected features), not a full causal
  model -- building and validating a causal graph for COMPAS was out of
  scope for the timeframe. See the docstring in `src/metrics.py`.
- **The argumentation module** (`src/05_explain_argumentation.py`) is a
  from-scratch grounded-semantics implementation, not the existing
  `python-argumentation` (PyArg) library on PyPI. That library exists and
  works, but would only have saved the ~20-line fixpoint loop itself --
  the feature-to-argument extraction and defeat-rule design still had to
  be written by hand either way.
- **Robustness testing of the fairness-mitigated model** uses a linear
  substitute (the highest-weighted component of Fairlearn's
  `ExponentiatedGradient` mixture) to compute FGSM gradients, since the
  mitigator itself has no single differentiable decision function.
  Degradation is still measured on the real mitigated model's predictions
  (a standard substitute/transfer-attack setup), not the substitute's.
- **Random Forest** is wired into the model factory and baseline training,
  but SHAP, the argumentation module, and ART's gradient attack all
  currently assume a linear model (`LinearExplainer`, `coef_`-based
  arguments, and FGSM respectively). Extending these to Random Forest
  (`TreeExplainer`, and a black-box ART attack like HopSkipJump instead of
  FGSM) is a scoped stretch goal, not yet implemented.

## Key results so far

**Fairness mitigation, three ways** (`03_fairness.py`, one method per
AEQUITAS Fair-by-Design category, all targeting the baseline's 0.305
equalized-odds gap):

| | equalized-odds diff | accuracy | counterfactual flip rate |
|---|---|---|---|
| Baseline | 0.305 | 0.676 | 0.03 |
| Pre-processing (reweighing) | 0.311 (no effect) | 0.676 | 0.04 |
| In-processing (ExponentiatedGradient) | 0.098 | 0.566 | 0.13 |
| Post-processing (ThresholdOptimizer) | 0.019 (best) | 0.635 (best among effective methods) | 0.26 (worst) |

Three findings worth the report's attention:
- **Reweighing does essentially nothing here.** Its mechanism only acts
  through whatever correlation exists between race and the *other*
  features (race itself is excluded from the model), and that correlation,
  combined with a training set that isn't wildly imbalanced by
  (group, label), is too weak to move the decision boundary.
- **Post-processing gets the best group-fairness numbers at the lowest
  accuracy cost -- but the worst individual-fairness cost.** Its
  counterfactual (matched-pair) flip rate is 6-8x every other condition's,
  because per-group thresholds are, definitionally, different decision
  rules for otherwise-identical individuals depending on group membership.
  This is the classic group-fairness-vs-individual-fairness tension
  (Hardt et al., 2016), reproduced directly in this dataset.
- **In-processing is the most robust to adversarial perturbation of the
  effective mitigations but costs the most accuracy**, and (per the
  robustness stage below) degrades *faster* than the unmitigated baseline
  under FGSM. Fairness, accuracy, and robustness pull in different
  directions depending on which mitigation category is used -- exactly the
  cross-pillar interaction this project is meant to surface.

Only the in-processing model is carried into the robustness and privacy
stages (see "Scope and known limitations"): the mitigated model there
degrades to 0.426 accuracy under FGSM epsilon=0.2 (baseline: 0.653), while
its equalized-odds gap widens from 0.098 to 0.228 under the same attack.
