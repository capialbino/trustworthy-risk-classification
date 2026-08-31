# ALTAI-style audit summary -- model: rf

## 2. Technical Robustness And Safety
*Pipeline stage(s): 06_robustness.py*

Under HopSkipJump at epsilon=5.0: baseline: accuracy 0.693 -> 0.405, equalized-odds 0.308 -> 0.095; preprocessing: accuracy 0.681 -> 0.448, equalized-odds 0.097 -> 0.043; inprocessing: accuracy 0.646 -> 0.478, equalized-odds 0.174 -> 0.014; postprocessing: accuracy 0.653 -> 0.426, equalized-odds 0.044 -> 0.427. Notably, post-processing's equalized-odds gap under attack (0.427) exceeds the unmitigated baseline's own under-attack gap (0.095) -- a fairness gain measured on clean data that does not survive adversarial perturbation.

## 3. Privacy And Data Governance
*Pipeline stage(s): 07_privacy_dp.py*

DP RandomForest across privacy budgets -- epsilon=0.1: accuracy=0.586, equalized-odds diff=0.135; epsilon=0.5: accuracy=0.586, equalized-odds diff=0.122; epsilon=1.0: accuracy=0.571, equalized-odds diff=0.083; epsilon=5.0: accuracy=0.588, equalized-odds diff=0.128; epsilon=10.0: accuracy=0.588, equalized-odds diff=0.128.

## 4. Transparency
*Pipeline stage(s): 04_explain_shap.py, 05_explain_argumentation.py*

Explanations available for 4/4 fairness stages (baseline, preprocessing, inprocessing, postprocessing). 5 baseline example predictions explained both ways: SHAP gives continuous per-feature attributions; the Dung grounded-semantics module gives a binary justified/defeated split (avg 4.2 justified arguments per example). Known limitation: the argumentation module's justified-argument claim is not guaranteed to match the model's actual predicted label -- grounded semantics resolves the strongest pairwise conflict, not the additive sum the underlying classifier actually thresholds on (a concrete divergence was found and verified under the pre-processing stage).

## 5. Diversity Non Discrimination And Fairness
*Pipeline stage(s): 03_fairness.py*

Baseline equalized-odds difference 0.308 (statistical parity diff 0.267, predictive parity diff 0.096, accuracy 0.693). Pre-processing (Disparate Impact Remover): equalized-odds diff 0.097, accuracy 0.681. In-processing (ExponentiatedGradient): equalized-odds diff 0.174, accuracy 0.646. Post-processing (ThresholdOptimizer): equalized-odds diff 0.044, accuracy 0.653.

## 7. Accountability
*Pipeline stage(s): all stages*

Every stage is an independently re-runnable script with metrics/models persisted to results/ and models/, so any reported number can be reproduced or re-audited from a checked-out commit.

## Known limitations
- Counterfactual fairness uses a nearest-neighbor matched-pair proxy, not a causal model (out of scope for the project timeframe).
- Explainability (04/05) and robustness (06) are evaluated against all 4 fairness stages (baseline plus the 3 mitigations); privacy (07) trains its own differentially private models independently and is not evaluated on top of the fairness-mitigated models -- combining DP training with a fairness mitigation was scoped out given the timeframe.
- In-processing's substitute/transfer setup (explainability and robustness) uses ExponentiatedGradient's highest-weighted mixture component, an approximation of the real mixture; post-processing's substitute is the exact baseline model itself (ThresholdOptimizer with prefit=True never retrains it), so that one is not an approximation. Degradation/attributions are still evaluated against the real stage model's own predictions in both cases.
- Only the African-American / Caucasian subgroup split is evaluated; other race categories in the raw COMPAS data were excluded to match the standard binary comparison used across the fairness literature on this dataset.