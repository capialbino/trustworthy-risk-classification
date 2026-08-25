# ALTAI-style audit summary -- model: rf

## 2. Technical Robustness And Safety
*Pipeline stage(s): 06_robustness.py*

At FGSM epsilon=5.0: baseline accuracy 0.705 -> 0.380 (equalized-odds diff 0.306 -> 0.198); mitigated accuracy 0.665 -> 0.510.

## 3. Privacy And Data Governance
*Pipeline stage(s): 07_privacy_dp.py*

DP LogisticRegression across privacy budgets -- epsilon=0.1: accuracy=0.586, equalized-odds diff=0.135; epsilon=0.5: accuracy=0.586, equalized-odds diff=0.122; epsilon=1.0: accuracy=0.571, equalized-odds diff=0.083; epsilon=5.0: accuracy=0.588, equalized-odds diff=0.128; epsilon=10.0: accuracy=0.588, equalized-odds diff=0.128.

## 4. Transparency
*Pipeline stage(s): 04_explain_shap.py, 05_explain_argumentation.py*

5 example predictions explained both ways: SHAP gives continuous per-feature attributions; the Dung grounded-semantics module gives a binary justified/defeated split (avg 4.2 justified arguments per example).

## 5. Diversity Non Discrimination And Fairness
*Pipeline stage(s): 03_fairness.py*

Baseline equalized-odds difference 0.308 (statistical parity diff 0.267, predictive parity diff 0.096, accuracy 0.693). Pre-processing (Disparate Impact Remover): equalized-odds diff 0.097, accuracy 0.681. In-processing (ExponentiatedGradient): equalized-odds diff 0.174, accuracy 0.646. Post-processing (ThresholdOptimizer): equalized-odds diff 0.044, accuracy 0.653.

## 7. Accountability
*Pipeline stage(s): all stages*

Every stage is an independently re-runnable script with metrics/models persisted to results/ and models/, so any reported number can be reproduced or re-audited from a checked-out commit.

## Known limitations
- Counterfactual fairness uses a nearest-neighbor matched-pair proxy, not a causal model (out of scope for the project timeframe).
- Three mitigation methods (one per AEQUITAS Fair-by-Design category: pre/in/post-processing) are compared in 03_fairness.py, but only the in-processing model is carried forward into the robustness and privacy stages -- extending those to all three was scoped out given the timeframe.
- Robustness evaluation of the fairness-mitigated model uses a linear substitute for gradient computation (ExponentiatedGradient has no single differentiable decision function); degradation is still measured on the real mitigated model.
- Only the African-American / Caucasian subgroup split is evaluated; other race categories in the raw COMPAS data were excluded to match the standard binary comparison used across the fairness literature on this dataset.