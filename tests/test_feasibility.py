"""Structural-feasibility assertions: detectors attach to the right family.

These tests record the structural feasibility result that the feasibility matrix
is regenerated from: TreeSHAP attaches to a GBDT and FAILS on a net; Integrated
Gradients attaches to a net and is N/A on a GBDT.
"""
import numpy as np
import pytest

from repro import detection as Det


@pytest.fixture(scope="module")
def fitted_models():
    rng = np.random.RandomState(0)
    n, d = 200, 6
    X = rng.rand(n, d).astype(np.float32)
    y = (X[:, 0] + 0.3 * rng.rand(n) > 0.6).astype(int)

    from sklearn.neural_network import MLPClassifier
    from xgboost import XGBClassifier

    gb = XGBClassifier(n_estimators=30, max_depth=3, eval_metric="logloss",
                       random_state=0).fit(X, y)
    mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=200,
                        random_state=0).fit(X, y)
    return gb, mlp, X


def test_structural_assertions(fitted_models):
    gb, mlp, X = fitted_models
    out = Det.assert_structural_feasibility(gb, mlp, X)
    assert out["treeshap_on_gbdt"] is True
    assert out["treeshap_on_net_fails_as_expected"] is True
    assert out["ig_on_net"] is True
    assert out["ig_on_gbdt_structural_na"] is True


def test_treeshap_attaches_to_gbdt(fitted_models):
    gb, _, X = fitted_models
    names = [f"f{i}" for i in range(X.shape[1])]
    res = Det.treeshap_attribution(gb, X, names, protected_idx=[0])
    assert res.method == "treeshap"
    assert set(res.mean_abs) == set(names)
    assert 0.0 <= res.protected_share <= 1.0


def test_ig_attaches_to_net(fitted_models):
    _, mlp, X = fitted_models
    names = [f"f{i}" for i in range(X.shape[1])]
    res = Det.integrated_gradients_attribution(mlp, X, names, protected_idx=[0])
    assert res.method == "integrated_gradients"
    assert 0.0 <= res.protected_share <= 1.0


def test_treeshap_refuses_net(fitted_models):
    _, mlp, X = fitted_models
    import shap
    with pytest.raises(Exception):
        shap.TreeExplainer(mlp).shap_values(X[:16])
