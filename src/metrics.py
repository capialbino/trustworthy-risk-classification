"""Fairness-metric computation shared across the fairness, robustness, and
privacy stages (03/06/07). Kept separate from utils.py (paths/IO/model
factory) because this is a distinct concern: given any fitted model and a
test set, compute the same AEQUITAS-style bias metrics regardless of which
stage or which perturbation (adversarial, differentially private, none)
produced the model's predictions -- that reuse is exactly why 06_robustness.py
and 07_privacy_dp.py can report fairness degradation with no duplicated logic.
"""

from __future__ import annotations

import inspect

import numpy as np
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
)
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

GROUP_LABEL = {0: "Caucasian", 1: "African-American"}


def group_metric_frame(y_true, y_pred, sensitive) -> MetricFrame:
    return MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "recall_tpr": recall_score,
            "fpr": false_positive_rate,
            "precision_ppv": precision_score,
            "accuracy": accuracy_score,
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive,
    )


def model_predict(model, X, protected) -> np.ndarray:
    """Hard predictions for any of: a plain sklearn estimator, Fairlearn's
    ExponentiatedGradient (in-processing), or Fairlearn's ThresholdOptimizer
    (post-processing) -- the last of these needs sensitive_features at
    *predict* time too (that's how per-group thresholds get applied), which
    the other two don't accept as a predict() argument at all. Detecting
    this via the predict signature keeps every caller (compute_all_metrics,
    robustness.py, privacy_dp.py) agnostic of which mitigation produced the
    model.
    """
    if "sensitive_features" in inspect.signature(model.predict).parameters:
        return model.predict(X, sensitive_features=protected)
    return model.predict(X)


def predict_proba_positive(model, X, protected) -> np.ndarray:
    """P(y=1) for a plain sklearn estimator, a Fairlearn ExponentiatedGradient
    reduction (probabilities via the semi-internal but stable _pmf_predict
    method), or a Fairlearn ThresholdOptimizer, which exposes neither and
    falls back to its hard 0/1 decision -- the counterfactual gap below is
    then a gap in decisions rather than probabilities, which is still a
    meaningful (if coarser) quantity.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "_pmf_predict"):
        return model._pmf_predict(X)[:, 1]
    return model_predict(model, X, protected).astype(float)


def counterfactual_gap(model, X, protected) -> float:
    """Matched-pair counterfactual-fairness proxy.

    True counterfactual fairness (Kusner et al., 2017) requires a causal
    model of how the protected attribute generates the other features --
    out of scope for this project's timeframe. As a practical stand-in: for
    each individual, find their nearest neighbor (on non-protected features)
    in the *other* racial group, and measure the average absolute gap in
    predicted probability between matched pairs. Large gaps indicate the
    model treats otherwise-similar individuals differently depending on
    (features correlated with) race, even though race itself is never a
    model input.
    """
    scaled = StandardScaler().fit_transform(X)
    group1_idx = np.where(protected.values == 1)[0]
    group0_idx = np.where(protected.values == 0)[0]

    nn0 = NearestNeighbors(n_neighbors=1).fit(scaled[group0_idx])
    _, nn_in_0 = nn0.kneighbors(scaled[group1_idx])
    matched_0 = group0_idx[nn_in_0.flatten()]

    probs = predict_proba_positive(model, X, protected)
    gaps = np.abs(probs[group1_idx] - probs[matched_0])
    return float(gaps.mean())


def compute_all_metrics(model, X, y, protected) -> dict:
    """AEQUITAS-style bias metrics (statistical parity, equalized odds,
    predictive parity, counterfactual matched-pair gap) plus overall and
    per-group accuracy, for any fitted model exposing .predict() (with or
    without a sensitive_features argument -- see model_predict).
    """
    y_pred = model_predict(model, X, protected)
    mf = group_metric_frame(y, y_pred, protected)
    by_group = mf.by_group.rename(index=GROUP_LABEL).to_dict()

    return {
        "by_group": by_group,
        "statistical_parity_difference": float(
            demographic_parity_difference(y, y_pred, sensitive_features=protected)
        ),
        "equalized_odds_difference": float(
            equalized_odds_difference(y, y_pred, sensitive_features=protected)
        ),
        "predictive_parity_difference": float(
            abs(mf.by_group["precision_ppv"].iloc[0] - mf.by_group["precision_ppv"].iloc[1])
        ),
        "counterfactual_matched_pair_gap": counterfactual_gap(model, X, protected),
        "overall_accuracy": float((y_pred == y).mean()),
    }
