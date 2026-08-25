# ALTAI-style audit summary -- model: logreg

## 2. Technical Robustness And Safety
*Pipeline stage(s): 06_robustness.py*

At FGSM epsilon=0.2: baseline accuracy 0.676 -> 0.653 (equalized-odds diff 0.305 -> 0.228); mitigated accuracy 0.566 -> 0.426.

## 3. Privacy And Data Governance
*Pipeline stage(s): 07_privacy_dp.py*

DP LogisticRegression across privacy budgets -- epsilon=0.1: accuracy=0.465, equalized-odds diff=0.028; epsilon=0.5: accuracy=0.564, equalized-odds diff=0.144; epsilon=1.0: accuracy=0.590, equalized-odds diff=0.147; epsilon=5.0: accuracy=0.605, equalized-odds diff=0.111; epsilon=10.0: accuracy=0.609, equalized-odds diff=0.127.

## 4. Transparency
*Pipeline stage(s): 04_explain_shap.py, 05_explain_argumentation.py*

5 example predictions explained both ways: SHAP gives continuous per-feature attributions; the Dung grounded-semantics module gives a binary justified/defeated split (avg 4.6 justified arguments per example).

## 5. Diversity Non Discrimination And Fairness
*Pipeline stage(s): 03_fairness.py*

Baseline equalized-odds difference 0.305 (statistical parity diff 0.257, predictive parity diff 0.117, accuracy 0.676). Pre-processing (Disparate Impact Remover): equalized-odds diff 0.085, accuracy 0.662. In-processing (ExponentiatedGradient): equalized-odds diff 0.098, accuracy 0.566. Post-processing (ThresholdOptimizer): equalized-odds diff 0.019, accuracy 0.635.

## 7. Accountability
*Pipeline stage(s): all stages*

Every stage is an independently re-runnable script with metrics/models persisted to results/ and models/, so any reported number can be reproduced or re-audited from a checked-out commit.

## Known limitations
- Counterfactual fairness uses a nearest-neighbor matched-pair proxy, not a causal model (out of scope for the project timeframe).
- Three mitigation methods (one per AEQUITAS Fair-by-Design category: pre/in/post-processing) are compared in 03_fairness.py, but only the in-processing model is carried forward into the robustness and privacy stages -- extending those to all three was scoped out given the timeframe.
- Robustness evaluation of the fairness-mitigated model uses a linear substitute for gradient computation (ExponentiatedGradient has no single differentiable decision function); degradation is still measured on the real mitigated model.
- Only the African-American / Caucasian subgroup split is evaluated; other race categories in the raw COMPAS data were excluded to match the standard binary comparison used across the fairness literature on this dataset.