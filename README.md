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
python 02_train_baseline.py          # unconstrained baseline (logreg or rf)
python 03_fairness.py                # bias metrics + pre/in/post-processing mitigation (3-way)
python 04_explain_shap.py            # SHAP (LinearExplainer/TreeExplainer), per fairness stage
python 05_explain_argumentation.py   # Dung grounded-semantics explanations, per fairness stage
python 06_robustness.py              # ART FGSM (logreg) / HopSkipJump (rf), all 4 fairness stages
python 07_privacy_dp.py              # diffprivlib DP training across epsilons
python 08_audit.py                   # aggregates everything into an ALTAI-style summary
python 09_visualize_results.py       # renders every stage's results as charts + one HTML page
```

Every stage accepts `--model {logreg,rf}`; stages 4 and 5 additionally
accept `--stage {baseline,preprocessing,inprocessing,postprocessing}`.
Omitting either flag opens an interactive menu instead of silently
defaulting to one choice -- both models are fully wired through every
pillar (fairness, explainability, robustness, privacy), not just logreg.

**To see everything at a glance:** open `results/figures/summary.html` in a
browser after running stage 9 -- it embeds every chart for both models and
all 4 fairness stages (with dropdowns to switch between them), plus the key
cross-pillar number, pulled live from that run's JSON (not hardcoded).

## Exploratory data analysis

`notebooks/01_eda.ipynb` looks at the bias already visible in the data
itself, before any model is trained -- run it after `01_data_prep.py` has
populated `data/raw/` and `data/processed/`. It reproduces the core plot
and statistic from ProPublica's original "Machine Bias" investigation
directly on this data (COMPAS's own score distribution by race, and its
~2x asymmetric false-positive/false-negative rates across race), and shows
why excluding race from the model's features (the baseline's design,
`01_data_prep.py`) doesn't by itself remove the disparity -- `priors_count`
alone correlates with race strongly enough to reconstruct much of it. This
is the empirical grounding for what `03_fairness.py` then measures and
tries to mitigate. It's a notebook deliberately (unlike every `src/`
stage): open it with `jupyter notebook notebooks/01_eda.ipynb`, or view it
pre-executed directly on GitHub.

## Repo layout

```
data/raw/            downloaded COMPAS csv (gitignored, re-fetched by 01_data_prep.py)
data/processed/      train/test splits + prep_summary.json (gitignored, regenerated)
models/              fitted models as .joblib (gitignored, regenerated)
src/                 numbered pipeline stages (01-09) + utils.py, metrics.py (shared, unnumbered)
notebooks/           01_eda.ipynb -- exploratory analysis of the raw/processed data, not a pipeline stage
results/<stage>/     JSON metrics per stage; results/figures/ has the PNGs + summary.html from stage 9
reports/             report.tex + references.bib + report.pdf (LaTeX write-up)
```

## Dataset

[ProPublica's COMPAS two-year recidivism dataset](https://github.com/propublica/compas-analysis),
filtered with the exact rule from ProPublica's own
[analysis notebook](https://github.com/propublica/compas-analysis/blob/master/Compas%20Analysis.ipynb)
(charge within 30 days of arrest, excludes unresolved recidivism flags and
ordinary traffic charges) -- verified to reproduce their own reported row
count (6,172) exactly; see `notebooks/01_eda.ipynb` for the check and for
further verified bias statistics (e.g. COMPAS's own false-positive/
-negative rates by race, matched to ProPublica's
[published methodology](https://www.propublica.org/article/how-we-analyzed-the-compas-recidivism-algorithm/)
to three decimal places). Restricted to African-American / Caucasian
defendants -- the standard binary split used throughout the fairness
literature on this dataset. `race` is kept only as the protected attribute
for group metrics, never as a model input (see `src/01_data_prep.py`).
UCI Adult/Census is a planned stretch addition if time allows, using the
same pipeline shape.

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
categories are implemented and compared in `03_fairness.py`: a Disparate
Impact Remover (pre), `ExponentiatedGradient` (in), `ThresholdOptimizer`
(post) -- see "Key results" below for how they compare, and for why
pre-processing ended up as DIR rather than the initially simpler
reweighing.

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
- **Explainability and robustness for the two Fairlearn mitigations** use a
  substitute/transfer setup, since neither is a single raw estimator SHAP's
  explainers or ART's attacks accept directly: in-processing is
  explained/attacked via `ExponentiatedGradient`'s highest-weighted mixture
  component (an approximation of the mixture); post-processing's substitute
  is the exact baseline model itself (`ThresholdOptimizer` with
  `prefit=True` never retrains it), so that one is not an approximation.
  Degradation/attributions are always evaluated against the real stage
  model's own predictions, never the substitute's.
- **Privacy (07) is not combined with the fairness mitigations from 03** --
  the DP models are trained independently (DP-LogisticRegression /
  DP-RandomForest from scratch), not as a DP version of the DIR-repaired or
  ExponentiatedGradient-constrained model. Combining DP training with a
  fairness mitigation was scoped out given the timeframe.
- **The argumentation module's `justified_arguments` is not guaranteed to
  match the model's actual predicted label** -- grounded semantics resolves
  the strongest pairwise conflict between features, not the additive sum a
  logistic-regression model actually thresholds on. A concrete case of this
  divergence was found and verified under the pre-processing stage; see the
  written report's Explainability results.

## Key results so far

See `reports/report.pdf` for the full write-up with all tables. Summary
below.

**Fairness mitigation, three ways**, for both models (`03_fairness.py`, one
method per AEQUITAS Fair-by-Design category, targeting the baseline's
equalized-odds gap):

| Stage | Accuracy (logreg / rf) | Eq. odds (logreg / rf) | CF gap (logreg / rf) |
|---|---|---|---|
| Baseline | 0.676 / 0.693 | 0.305 / 0.308 | 0.031 / 0.040 |
| Pre-processing (DIR) | 0.662 / 0.681 | 0.085 / 0.097 | 0.042 / 0.048 |
| In-processing (ExponentiatedGradient) | 0.566 / 0.646 | 0.098 / 0.174 | 0.130 / 0.156 |
| Post-processing (ThresholdOptimizer) | 0.635 / 0.653 | 0.019 / 0.044 | 0.263 / 0.247 |

Pre-processing wasn't always DIR. **Reweighing (Kamiran & Calders, 2012)
was tried first and found to do essentially nothing** (equalized-odds diff
0.305 -> 0.311, i.e. no improvement): it only acts through the *training
loss weighting*, and this dataset's (group, label) joint imbalance isn't
extreme enough to push the computed weights far from 1 (measured range:
0.87-1.20). Disparate Impact Remover (Feldman et al., 2015) instead
directly repairs each numeric feature's *distribution* to remove its
correlation with race, attacking the actual channel identified in
`notebooks/01_eda.ipynb` section 7 (`priors_count` correlates strongly with
race), for a fraction of in-processing's accuracy cost.

**Post-processing gets the best group-fairness numbers at the lowest
accuracy cost -- but by far the worst individual-fairness cost.** Its
counterfactual (matched-pair) flip rate is 6-8x every other condition's,
because per-group thresholds are, definitionally, different decision rules
for otherwise-identical individuals depending on group membership. This is
the classic group-fairness-vs-individual-fairness tension (Hardt et al.,
2016), reproduced directly on this dataset. Predictive parity difference
also gets *worse* under every mitigation, not better -- a direct instance
of the Kleinberg/Chouldechova impossibility result, since the base
recidivism rate differs by race in this data.

**Explainability (SHAP + a from-scratch Dung argumentation module,
`04_explain_shap.py` / `05_explain_argumentation.py`)** now run against all
4 fairness stages, for both models. Following one individual (logreg,
African-American, age 22, no priors) across stages: in the unmitigated
baseline, `age` dominates the decision (SHAP +0.577) even though a clean
record pushes the other way -- notable because `age` itself correlates
with race in this data (mean 37.8 vs. 32.3), a second proxy-bias channel
alongside `priors_count`. After DIR repair, the two groups' age
distributions converge and the *winning argument flips entirely*, from
`age` to `priors_count` -- direct evidence DIR changes *which reason* the
model gives, not just a summary statistic. Post-processing's SHAP
attributions are always identical to the baseline's by construction
(`ThresholdOptimizer(prefit=True)` never retrains anything); a genuine
limitation was also found: the argumentation module's justified argument
can disagree with the model's actual predicted label, since it resolves
the strongest pairwise conflict, not the additive sum the classifier
thresholds on.

**Robustness (`06_robustness.py`, FGSM for logreg / HopSkipJump for rf,
full test set, all 4 fairness stages)** -- the single most report-worthy
finding: whether a fairness mitigation helps or hurts robustness *flips
sign between the two models*. For logreg, every mitigation is more fragile
than the baseline (in-processing dramatically so, 0.141 accuracy drop vs.
baseline's 0.022). For rf, every mitigation is *more* robust than the
baseline (baseline drops 0.287, all three mitigations drop less). Worse:
a fairness gain measured on clean data doesn't necessarily survive attack
at all -- rf's post-processing has the best equalized-odds gap of all 4
stages when clean (0.044) but the *worst* under the strongest attack
tested (0.427), exceeding even the unmitigated baseline's under-attack gap
(0.095).

**Privacy (`07_privacy_dp.py`, diffprivlib, both models, epsilon in
{0.1, 0.5, 1.0, 5.0, 10.0})**: utility cost is substantial even at loose
budgets (DP logreg tops out at 0.609 accuracy at epsilon=10, still 6.7
points below non-private; DP rf is essentially flat around 0.57-0.59
across the whole epsilon range, suggesting the fixed `max_depth=5`
constraint, not epsilon, is the binding limitation). The documented risk
that DP disproportionately harms the minority subgroup is **not** clearly
reproduced on this dataset (African-American accuracy is consistently
equal to or higher than Caucasian's under DP-logreg). Equalized-odds
*appears* to improve under DP for both models, but this should be read
skeptically -- more likely an artifact of noise collapsing the model's
overall discriminative power than a genuine fairness gain.
