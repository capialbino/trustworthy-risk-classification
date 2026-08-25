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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from utils import RANDOM_STATE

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
    (post-processing). The latter two need sensitive_features at *predict*
    time too (that's how per-group thresholds get applied), which a plain
    sklearn estimator doesn't accept as a predict() argument at all, and
    both sample randomly from a mixture/threshold-flip unless given a fixed
    random_state -- without it, results/*.json would differ on every run.
    Detecting both via the predict signature keeps every caller
    (compute_all_metrics, robustness.py, privacy_dp.py) agnostic of which
    mitigation produced the model.
    """
    params = inspect.signature(model.predict).parameters
    kwargs = {}
    if "sensitive_features" in params:
        kwargs["sensitive_features"] = protected
    if "random_state" in params:
        kwargs["random_state"] = RANDOM_STATE
    return model.predict(X, **kwargs)


def predict_proba_positive(model, X, protected) -> np.ndarray:
    """P(y=1) for a plain sklearn estimator, or for either Fairlearn
    reduction (ExponentiatedGradient, ThresholdOptimizer) via the
    semi-internal but stable _pmf_predict method -- both expose it, though
    for ThresholdOptimizer it's sparse (a handful of distinct values, since
    post-processing is fundamentally a per-group threshold rather than a
    smooth score; Hardt et al.'s method randomizes between two decision
    rules only for individuals near the threshold). counterfactual_gap
    deliberately does NOT use this (see its own docstring) -- it needs hard
    decisions specifically, not a continuous score.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    params = inspect.signature(model._pmf_predict).parameters
    kwargs = {"sensitive_features": protected} if "sensitive_features" in params else {}
    return model._pmf_predict(X, **kwargs)[:, 1]


def counterfactual_gap(model, X, protected) -> float:
    """Matched-pair counterfactual-fairness proxy.

    True counterfactual fairness (Kusner et al., 2017) requires a causal
    model of how the protected attribute generates the other features --
    out of scope for this project's timeframe. As a practical stand-in: for
    each individual, find their nearest neighbor (on non-protected features)
    in the *other* racial group, and measure how often the matched pair gets
    a *different hard decision* -- a counterfactual flip rate. Always uses
    hard predictions (not predict_proba) even for models that do expose a
    continuous score: ThresholdOptimizer has no meaningful continuous score
    at all (post-processing IS the threshold, so its output is inherently a
    0/1 decision), and mixing a continuous-probability gap for some models
    with a discrete-decision gap for others would put them on different,
    non-comparable scales in the same report.
    """
    scaled = StandardScaler().fit_transform(X)
    group1_idx = np.where(protected.values == 1)[0]
    group0_idx = np.where(protected.values == 0)[0]

    nn0 = NearestNeighbors(n_neighbors=1).fit(scaled[group0_idx])
    _, nn_in_0 = nn0.kneighbors(scaled[group1_idx])
    matched_0 = group0_idx[nn_in_0.flatten()]

    preds = model_predict(model, X, protected).astype(float)
    gaps = np.abs(preds[group1_idx] - preds[matched_0])
    return float(gaps.mean())


def compute_all_metrics(model, X, y, protected) -> dict:
    """AEQUITAS-style bias metrics (statistical parity, equalized odds,
    predictive parity, counterfactual matched-pair gap) plus standard
    classification metrics (accuracy, precision, recall, F1, ROC AUC),
    overall and per-group, for any fitted model exposing .predict() (with
    or without a sensitive_features argument -- see model_predict).

    ROC AUC uses predict_proba_positive's continuous score for every model
    type (see that function's docstring for the ThresholdOptimizer caveat:
    its score is sparse, so its AUC is a coarser summary than the other
    models' but still a valid ranking-quality measure).
    """
    y_pred = model_predict(model, X, protected)
    y_score = predict_proba_positive(model, X, protected)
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
        "precision": float(precision_score(y, y_pred)),
        "recall": float(recall_score(y, y_pred)),
        "f1": float(f1_score(y, y_pred)),
        "roc_auc": float(roc_auc_score(y, y_score)),
    }
