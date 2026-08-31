# ALTAI-style audit summary -- model: logreg

## 2. Technical Robustness And Safety
*Pipeline stage(s): 06_robustness.py*

Under FastGradientMethod at epsilon=0.2: baseline: accuracy 0.676 -> 0.653, equalized-odds 0.305 -> 0.228; preprocessing: accuracy 0.662 -> 0.626, equalized-odds 0.085 -> 0.035; inprocessing: accuracy 0.566 -> 0.426, equalized-odds 0.098 -> 0.125; postprocessing: accuracy 0.635 -> 0.601, equalized-odds 0.019 -> 0.204.

## 3. Privacy And Data Governance
*Pipeline stage(s): 07_privacy_dp.py*

DP LogisticRegression across privacy budgets -- epsilon=0.1: accuracy=0.465, equalized-odds diff=0.028; epsilon=0.5: accuracy=0.564, equalized-odds diff=0.144; epsilon=1.0: accuracy=0.590, equalized-odds diff=0.147; epsilon=5.0: accuracy=0.605, equalized-odds diff=0.111; epsilon=10.0: accuracy=0.609, equalized-odds diff=0.127.

## 4. Transparency
*Pipeline stage(s): 04_explain_shap.py, 05_explain_argumentation.py*

Explanations available for 4/4 fairness stages (baseline, preprocessing, inprocessing, postprocessing). 5 baseline example predictions explained both ways: SHAP gives continuous per-feature attributions; the Dung grounded-semantics module gives a binary justified/defeated split (avg 4.4 justified arguments per example). Known limitation: the argumentation module's justified-argument claim is not guaranteed to match the model's actual predicted label -- grounded semantics resolves the strongest pairwise conflict, not the additive sum the underlying classifier actually thresholds on (a concrete divergence was found and verified under the pre-processing stage).

## 5. Diversity Non Discrimination And Fairness
*Pipeline stage(s): 03_fairness.py*

Baseline equalized-odds difference 0.305 (statistical parity diff 0.257, predictive parity diff 0.117, accuracy 0.676). Pre-processing (Disparate Impact Remover): equalized-odds diff 0.085, accuracy 0.662. In-processing (ExponentiatedGradient): equalized-odds diff 0.098, accuracy 0.566. Post-processing (ThresholdOptimizer): equalized-odds diff 0.019, accuracy 0.635.

## 7. Accountability
*Pipeline stage(s): all stages*

Every stage is an independently re-runnable script with metrics/models persisted to results/ and models/, so any reported number can be reproduced or re-audited from a checked-out commit.

## Known limitations
- Counterfactual fairness uses a nearest-neighbor matched-pair proxy, not a causal model (out of scope for the project timeframe).
- Explainability (04/05) and robustness (06) are evaluated against all 4 fairness stages (baseline plus the 3 mitigations); privacy (07) trains its own differentially private models independently and is not evaluated on top of the fairness-mitigated models -- combining DP training with a fairness mitigation was scoped out given the timeframe.
- In-processing's substitute/transfer setup (explainability and robustness) uses ExponentiatedGradient's highest-weighted mixture component, an approximation of the real mixture; post-processing's substitute is the exact baseline model itself (ThresholdOptimizer with prefit=True never retrains it), so that one is not an approximation. Degradation/attributions are still evaluated against the real stage model's own predictions in both cases.
- Only the African-American / Caucasian subgroup split is evaluated; other race categories in the raw COMPAS data were excluded to match the standard binary comparison used across the fairness literature on this dataset.