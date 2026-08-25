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
software that doesn't exist to install. Right now only the in-processing
category (`ExponentiatedGradient`) is implemented; pre- and
post-processing mitigations are discussed as categories but not yet run
as separate experiments (see below).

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

## Key result so far

Fairlearn's `ExponentiatedGradient` under an `EqualizedOdds` constraint cuts
the baseline's equalized-odds gap roughly 4-5x (~0.30 -> ~0.07-0.09
depending on run), but this is not a free lunch: overall accuracy drops
substantially, predictive parity gets *worse*, and the mitigated model
degrades more under adversarial perturbation than the unconstrained
baseline does. This tension across pillars -- not any single pillar's
number in isolation -- is the intended finding of this project.
