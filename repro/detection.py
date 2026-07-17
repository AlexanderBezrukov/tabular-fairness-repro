"""Bias-detection / attribution methods, run only where structurally feasible.

Feasible, implemented here:
- TreeSHAP (``shap.TreeExplainer``)        -> GBDT only.
- Integrated Gradients (``captum``)        -> Net only.

For the IG path we reconstruct the trained sklearn ``MLPClassifier``'s exact
forward pass as a small differentiable Torch module (from ``coefs_`` /
``intercepts_``), which is what lets captum attach. This is a faithful
attribution of the trained net, not a re-trained surrogate.

Declared-but-not-run (research prototype / structural):
- LRP, InsideBias, IFBiD, TCAV, concept-erasure: emit "N/A (structural)" for
  GBDT and are marked "research-prototype, out of core" for Net/TabPFN. They are
  declared in the feasibility spec (see :mod:`repro.latex`) and NOT attempted.

``assert_structural_feasibility`` programmatically verifies that TreeSHAP attaches
to a GBDT and FAILS on a net, and that IG attaches to a net and is N/A on a GBDT.
The recorded outcomes populate the feasibility matrix.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------- #
@dataclass
class AttributionResult:
    method: str
    mean_abs: dict          # feature -> mean |attribution|
    protected_share: float  # fraction of total attribution on protected feats


def _protected_share(mean_abs_vec: np.ndarray, protected_idx: list[int]) -> float:
    total = float(np.sum(mean_abs_vec))
    if total <= 0:
        return float("nan")
    return float(np.sum(mean_abs_vec[protected_idx]) / total)


# --------------------------------------------------------------------------- #
# TreeSHAP — GBDT only
# --------------------------------------------------------------------------- #
def treeshap_attribution(model, X, feature_names, protected_idx) -> AttributionResult:
    import shap

    X = np.asarray(X)
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    # Binary classifiers may return a list [neg, pos] or an array.
    if isinstance(sv, list):
        sv = sv[-1]
    sv = np.asarray(sv)
    if sv.ndim == 3:           # (n, features, classes)
        sv = sv[..., -1]
    mean_abs = np.mean(np.abs(sv), axis=0)
    return AttributionResult(
        method="treeshap",
        mean_abs={feature_names[i]: float(mean_abs[i]) for i in range(len(feature_names))},
        protected_share=_protected_share(mean_abs, protected_idx),
    )


# --------------------------------------------------------------------------- #
# Integrated Gradients — Net only (torch reconstruction of the trained MLP)
# --------------------------------------------------------------------------- #
def _mlp_to_torch(mlp):
    import torch
    import torch.nn as nn

    layers = []
    n_layers = len(mlp.coefs_)
    for i, (W, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
        lin = nn.Linear(W.shape[0], W.shape[1])
        with torch.no_grad():
            lin.weight.copy_(torch.tensor(W.T, dtype=torch.float32))
            lin.bias.copy_(torch.tensor(b, dtype=torch.float32))
        layers.append(lin)
        if i < n_layers - 1:
            act = {"relu": nn.ReLU(), "tanh": nn.Tanh(),
                   "logistic": nn.Sigmoid(), "identity": nn.Identity()}[
                mlp.activation]
            layers.append(act)
    layers.append(nn.Sigmoid())     # binary out unit -> P(y=1)
    net = nn.Sequential(*layers)
    net.eval()
    return net


def integrated_gradients_attribution(mlp, X, feature_names, protected_idx) -> AttributionResult:
    import torch
    from captum.attr import IntegratedGradients

    net = _mlp_to_torch(mlp)
    X = np.asarray(X, dtype=np.float32)
    inp = torch.tensor(X, requires_grad=True)
    baseline = torch.tensor(np.median(X, axis=0, keepdims=True).repeat(len(X), 0),
                            dtype=torch.float32)
    ig = IntegratedGradients(net)
    attr = ig.attribute(inp, baselines=baseline, n_steps=32)
    attr = attr.detach().cpu().numpy()
    mean_abs = np.mean(np.abs(attr), axis=0)
    return AttributionResult(
        method="integrated_gradients",
        mean_abs={feature_names[i]: float(mean_abs[i]) for i in range(len(feature_names))},
        protected_share=_protected_share(mean_abs, protected_idx),
    )


# --------------------------------------------------------------------------- #
# Programmatic structural-feasibility assertions
# --------------------------------------------------------------------------- #
def assert_structural_feasibility(gbdt_model, mlp_model, X) -> dict:
    """Verify the structural feasibility claims and return their outcomes.

    Returns a dict of {claim: bool} where True means "behaved as the structural
    claim predicts". These outcomes are what the feasibility matrix is
    regenerated from — nothing is hard-coded as feasible/infeasible.
    """
    import shap

    X = np.asarray(X)[:64]      # small sample is enough for the attach/fail test
    out = {}

    # 1) TreeSHAP attaches to GBDT.
    try:
        shap.TreeExplainer(gbdt_model).shap_values(X)
        out["treeshap_on_gbdt"] = True
    except Exception:
        out["treeshap_on_gbdt"] = False

    # 2) TreeSHAP FAILS to attach to a net (expected).
    try:
        shap.TreeExplainer(mlp_model).shap_values(X)
        out["treeshap_on_net_fails_as_expected"] = False     # it unexpectedly worked
    except Exception:
        out["treeshap_on_net_fails_as_expected"] = True

    # 3) IG attaches to the net.
    try:
        integrated_gradients_attribution(
            mlp_model, X, [f"f{i}" for i in range(X.shape[1])], [0]
        )
        out["ig_on_net"] = True
    except Exception:
        out["ig_on_net"] = False

    # 4) IG is structurally N/A on a GBDT (no differentiable forward pass to
    #    reconstruct). We confirm the GBDT exposes no coefs_/parameters captum
    #    could attach to.
    out["ig_on_gbdt_structural_na"] = not hasattr(gbdt_model, "coefs_")

    return out
