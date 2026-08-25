# ALTAI-style audit summary -- model: logreg

## 2. Technical Robustness And Safety
*Pipeline stage(s): robustness.py*

At FGSM epsilon=0.2: baseline accuracy 0.676 -> 0.653 (equalized-odds diff 0.305 -> 0.228); mitigated accuracy 0.571 -> 0.423.

## 3. Privacy And Data Governance
*Pipeline stage(s): privacy_dp.py*

DP LogisticRegression across privacy budgets -- epsilon=0.1: accuracy=0.380, equalized-odds diff=0.213; epsilon=0.5: accuracy=0.533, equalized-odds diff=0.071; epsilon=1.0: accuracy=0.598, equalized-odds diff=0.160; epsilon=5.0: accuracy=0.593, equalized-odds diff=0.144; epsilon=10.0: accuracy=0.623, equalized-odds diff=0.250.

## 4. Transparency
*Pipeline stage(s): explain_shap.py, explain_argumentation.py*

5 example predictions explained both ways: SHAP gives continuous per-feature attributions; the Dung grounded-semantics module gives a binary justified/defeated split (avg 4.6 justified arguments per example).

## 5. Diversity Non Discrimination And Fairness
*Pipeline stage(s): fairness.py*

Baseline equalized-odds difference 0.305 (statistical parity diff 0.257, predictive parity diff 0.117) -> after fairlearn.ExponentiatedGradient(constraints=EqualizedOdds), equalized-odds difference 0.045. Counterfactual matched-pair gap: 0.026 -> 0.034.

## 7. Accountability
*Pipeline stage(s): all stages*

Every stage is an independently re-runnable script with metrics/models persisted to results/ and models/, so any reported number can be reproduced or re-audited from a checked-out commit.

## Known limitations
- Counterfactual fairness uses a nearest-neighbor matched-pair proxy, not a causal model (out of scope for the project timeframe).
- Robustness evaluation of the fairness-mitigated model uses a linear substitute for gradient computation (ExponentiatedGradient has no single differentiable decision function); degradation is still measured on the real mitigated model.
- Only the African-American / Caucasian subgroup split is evaluated; other race categories in the raw COMPAS data were excluded to match the standard binary comparison used across the fairness literature on this dataset.