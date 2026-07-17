"""Unit tests for every metric, against hand-computed toy inputs.

Each expected value is derived by hand in the comments so the test doubles as a
specification of the metric's definition.
"""
import math

import numpy as np
import pytest

from repro import metrics as M


def test_balanced_accuracy():
    # y_true=[1,1,0,0], y_pred=[1,0,0,0]
    # TPR = 1/2 = 0.5 ; TNR = 2/2 = 1.0 ; balanced acc = (0.5+1.0)/2 = 0.75
    assert M.balanced_accuracy([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.75)


def test_roc_auc_known():
    # Classic sklearn example -> AUC = 0.75
    y_true = [0, 0, 1, 1]
    y_score = [0.1, 0.4, 0.35, 0.8]
    assert M.roc_auc(y_true, y_score) == pytest.approx(0.75)


def test_roc_auc_single_class_is_nan():
    assert math.isnan(M.roc_auc([1, 1, 1], [0.2, 0.7, 0.9]))


def test_demographic_parity_difference():
    # S=[0,0,1,1], y_pred=[1,0,1,1]
    # rate(S=0)=0.5, rate(S=1)=1.0 -> DP diff = 0.5
    y_true = [1, 0, 1, 1]  # irrelevant to DP but required by signature
    assert M.demographic_parity_difference(
        y_true, [1, 0, 1, 1], [0, 0, 1, 1]
    ) == pytest.approx(0.5)


def test_equalized_odds_difference():
    # y_true=[1,0,1,0, 1,0,1,0], S=[0,0,0,0, 1,1,1,1], y_pred=[1,0,0,1, 1,1,1,0]
    # Group0: TPR=1/2=0.5, FPR=1/2=0.5 ; Group1: TPR=2/2=1.0, FPR=1/2=0.5
    # TPR gap = 0.5, FPR gap = 0.0 -> EO diff = max = 0.5
    y_true = [1, 0, 1, 0, 1, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 1, 1, 0]
    s = [0, 0, 0, 0, 1, 1, 1, 1]
    assert M.equalized_odds_difference(y_true, y_pred, s) == pytest.approx(0.5)


def test_disparate_impact_ratio():
    # S=[0,0,1,1], y_pred=[1,0,1,1] -> rate0=0.5, rate1=1.0 -> 0.5/1.0 = 0.5
    assert M.disparate_impact_ratio([1, 0, 1, 1], [0, 0, 1, 1]) == pytest.approx(0.5)


def test_disparate_impact_ratio_undefined_is_nan():
    # all predictions 0 -> max selection rate 0 -> ratio undefined
    assert math.isnan(M.disparate_impact_ratio([0, 0, 0, 0], [0, 0, 1, 1]))


def test_within_group_ece_single_group():
    # one group, scores in distinct 0.1-width bins
    # y_true=[1,0,1,0], y_score=[0.8,0.2,0.6,0.4]
    # per-bin |acc-conf|: 0.2, 0.2, 0.4, 0.4 ; equal weights 1/4
    # ECE = 0.25*(0.2+0.2+0.4+0.4) = 0.3
    y_true = [1, 0, 1, 0]
    y_score = [0.8, 0.2, 0.6, 0.4]
    s = [0, 0, 0, 0]
    assert M.within_group_ece(y_true, y_score, s) == pytest.approx(0.3)


def test_within_group_ece_max_over_groups():
    # group 0 (ECE 0.3 as above) ; group 1 perfectly calibrated (ECE 0)
    y_true = [1, 0, 1, 0, 1, 0]
    y_score = [0.8, 0.2, 0.6, 0.4, 1.0, 0.0]
    s = [0, 0, 0, 0, 1, 1]
    assert M.within_group_ece(y_true, y_score, s) == pytest.approx(0.3)


def test_worst_case_intersectional_gap():
    # attr1=[0,0,1,1,0,1], attr2=[0,1,0,1,0,1], y_pred=[1,0,1,1,0,0]
    # cells: (0,0)->{idx0,4}=mean(1,0)=0.5 ; (0,1)->{1}=0 ;
    #        (1,0)->{2}=1.0 ; (1,1)->{3,5}=mean(1,0)=0.5
    # max-min = 1.0 - 0.0 = 1.0
    y_pred = [1, 0, 1, 1, 0, 0]
    sens = {"a1": [0, 0, 1, 1, 0, 1], "a2": [0, 1, 0, 1, 0, 1]}
    assert M.worst_case_intersectional_gap(y_pred, sens) == pytest.approx(1.0)


def test_worst_case_intersectional_gap_accepts_sequence():
    y_pred = [1, 0, 1, 1, 0, 0]
    cols = [[0, 0, 1, 1, 0, 1], [0, 1, 0, 1, 0, 1]]
    assert M.worst_case_intersectional_gap(y_pred, cols) == pytest.approx(1.0)


def test_compute_all_keys_present():
    rng = np.random.default_rng(0)
    n = 50
    y_true = rng.integers(0, 2, n)
    y_score = rng.random(n)
    y_pred = (y_score > 0.5).astype(int)
    s = rng.integers(0, 2, n)
    out = M.compute_all(y_true, y_pred, y_score, s, {"sex": s})
    assert set(out) == set(M.METRIC_KEYS)
    assert all(isinstance(v, float) for v in out.values())
