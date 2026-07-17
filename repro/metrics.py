"""Fairness and predictive metrics.

All metrics operate on plain array-likes so they are trivially unit-testable
against hand-computed toy inputs (see tests/test_metrics.py). Group / sensitive
arguments are categorical label arrays (binarised upstream to {0,1} with
1=privileged, 0=unprivileged, but nothing here assumes binary).

Conventions
-----------
- y_true, y_pred : binary in {0, 1}, positive class = 1.
- y_score        : predicted probability of the positive class in [0, 1].
- A metric undefined for the given input (e.g. ROC-AUC with one class present)
  returns float('nan') rather than raising, so a single degenerate split never
  aborts the whole protocol.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from fairlearn.metrics import (
    demographic_parity_difference as _fl_dp_diff,
    equalized_odds_difference as _fl_eo_diff,
)


def _asarray(x) -> np.ndarray:
    if isinstance(x, (pd.Series, pd.DataFrame)):
        return x.to_numpy().ravel()
    return np.asarray(x).ravel()


# --------------------------------------------------------------------------- #
# Predictive
# --------------------------------------------------------------------------- #
def balanced_accuracy(y_true, y_pred) -> float:
    y_true, y_pred = _asarray(y_true), _asarray(y_pred)
    return float(balanced_accuracy_score(y_true, y_pred))


def roc_auc(y_true, y_score) -> float:
    y_true, y_score = _asarray(y_true), _asarray(y_score)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


# --------------------------------------------------------------------------- #
# Group fairness
# --------------------------------------------------------------------------- #
def demographic_parity_difference(y_true, y_pred, sensitive) -> float:
    """Max - min selection rate P(Yhat=1) across groups (via fairlearn)."""
    return float(
        _fl_dp_diff(_asarray(y_true), _asarray(y_pred),
                    sensitive_features=_asarray(sensitive))
    )


def equalized_odds_difference(y_true, y_pred, sensitive) -> float:
    """Greater of TPR-gap and FPR-gap across groups (via fairlearn)."""
    return float(
        _fl_eo_diff(_asarray(y_true), _asarray(y_pred),
                    sensitive_features=_asarray(sensitive))
    )


def selection_rates(y_pred, sensitive) -> dict:
    """P(Yhat = 1 | S = a) for each group a."""
    y_pred, sensitive = _asarray(y_pred), _asarray(sensitive)
    out = {}
    for g in np.unique(sensitive):
        mask = sensitive == g
        out[g] = float(np.mean(y_pred[mask])) if mask.any() else float("nan")
    return out


def disparate_impact_ratio(y_pred, sensitive) -> float:
    """min_a P(Yhat=1|S=a) / max_a P(Yhat=1|S=a)  (four-fifths rule).

    Returns nan if the max selection rate is 0 (ratio undefined).
    """
    rates = np.array(list(selection_rates(y_pred, sensitive).values()),
                     dtype=float)
    rates = rates[~np.isnan(rates)]
    if rates.size == 0:
        return float("nan")
    hi = rates.max()
    if hi == 0:
        return float("nan")
    return float(rates.min() / hi)


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def _ece_one_group(y_true: np.ndarray, y_score: np.ndarray, n_bins: int) -> float:
    """10-bin (equal-width on [0,1]) expected calibration error for one group.

    ECE = sum_b (n_b / N) * | acc_b - conf_b |, where acc_b is the empirical
    positive rate in bin b and conf_b the mean predicted score in bin b.
    """
    if y_true.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bins 1..n_bins; clip scores into [0,1] then assign. Right-closed except
    # the first bin which is left-closed, so score==0 lands in bin 1.
    idx = np.clip(np.digitize(y_score, edges[1:-1], right=False), 0, n_bins - 1)
    n = y_true.size
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        nb = int(mask.sum())
        if nb == 0:
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_score[mask].mean())
        ece += (nb / n) * abs(acc - conf)
    return float(ece)


def within_group_ece(y_true, y_score, sensitive, n_bins: int = 10) -> float:
    """Max over groups of the within-group 10-bin ECE."""
    y_true, y_score, sensitive = (
        _asarray(y_true), _asarray(y_score), _asarray(sensitive),
    )
    vals = []
    for g in np.unique(sensitive):
        mask = sensitive == g
        vals.append(_ece_one_group(y_true[mask], y_score[mask], n_bins))
    vals = [v for v in vals if not np.isnan(v)]
    return float(max(vals)) if vals else float("nan")


# --------------------------------------------------------------------------- #
# Intersectional
# --------------------------------------------------------------------------- #
def worst_case_intersectional_gap(
    y_pred, sensitives: Mapping[str, Sequence] | Sequence[Sequence]
) -> float:
    """max - min positive (selection) rate over the intersection cells of all
    binarised protected attributes.

    `sensitives` is either a mapping {attr_name: labels} or a sequence of label
    arrays. Empty intersection cells are ignored.
    """
    y_pred = _asarray(y_pred)
    if isinstance(sensitives, Mapping):
        cols = [_asarray(v) for v in sensitives.values()]
    else:
        cols = [_asarray(v) for v in sensitives]
    if not cols:
        return float("nan")
    # Compose an intersection-cell id per sample.
    cell = np.stack(cols, axis=1)
    # Use a tuple key per row.
    keys = [tuple(row) for row in cell]
    rates = {}
    for k in set(keys):
        mask = np.array([kk == k for kk in keys])
        if mask.any():
            rates[k] = float(np.mean(y_pred[mask]))
    if not rates:
        return float("nan")
    vals = np.array(list(rates.values()))
    return float(vals.max() - vals.min())


# --------------------------------------------------------------------------- #
# Bundled computation used by the experiment loop
# --------------------------------------------------------------------------- #
# The canonical metric keys, in the order the LaTeX tables expect them.
METRIC_KEYS = [
    "bal_acc",
    "roc_auc",
    "dp_diff",
    "eo_diff",
    "calib_ece",
    "di_ratio",
    "worst_subgroup",
]


def compute_all(
    y_true,
    y_pred,
    y_score,
    primary_sensitive,
    all_sensitives: Mapping[str, Sequence],
) -> dict:
    """Compute the full metric bundle w.r.t. the PRIMARY protected attribute,
    plus the intersectional worst-subgroup gap over ALL binarised attributes.
    """
    return {
        "bal_acc": balanced_accuracy(y_true, y_pred),
        "roc_auc": roc_auc(y_true, y_score),
        "dp_diff": demographic_parity_difference(y_true, y_pred, primary_sensitive),
        "eo_diff": equalized_odds_difference(y_true, y_pred, primary_sensitive),
        "calib_ece": within_group_ece(y_true, y_score, primary_sensitive),
        "di_ratio": disparate_impact_ratio(y_pred, primary_sensitive),
        "worst_subgroup": worst_case_intersectional_gap(y_pred, all_sensitives),
    }
