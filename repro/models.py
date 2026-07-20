"""Model registry across three architecture families.

Families
--------
- ``gbdt`` : XGBoost (primary) + LightGBM.
- ``net``  : sklearn ``MLPClassifier`` (+ FT-Transformer when its optional dep
             is installed).
- ``tabpfn``: TabPFN via the PriorLabs cloud (optional dep), applied only to
  size-eligible datasets. The run that produced the shipped cache was served
  TabPFN v3 (June 2026).

All estimators use DOCUMENTED LIBRARY DEFAULTS (lightly fixed for runtime), held
IDENTICAL across every mitigation method. No tuning to win. The optional
``light_grid`` in the config, if non-empty, is applied identically to every
method's base estimator and logged.

A uniform ``fit_estimator`` applies sample weights natively where the estimator
supports them (XGBoost, LightGBM) and via deterministic weighted resampling
otherwise (MLP), so pre-processing mitigations (e.g. Reweighing) work across all
architectures.
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


@dataclass
class ModelSpec:
    name: str
    family: str                       # "gbdt" | "net" | "tabpfn"
    requires: Optional[str]           # optional dependency module, or None
    factory: Callable                 # (seed:int, cfg:dict) -> estimator
    supports_sample_weight: bool
    stochastic: bool                  # True => average over init seeds

    @property
    def available(self) -> bool:
        # `requires` may list alternatives separated by "|" (any one suffices).
        if self.requires is None:
            return True
        return any(_has(m) for m in self.requires.split("|"))


# --------------------------------------------------------------------------- #
# Factories (documented defaults)
# --------------------------------------------------------------------------- #
def _xgb(seed: int, cfg: dict):
    from xgboost import XGBClassifier

    params = dict(n_estimators=200, max_depth=4, learning_rate=0.1,
                  subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                  eval_metric="logloss", n_jobs=2, random_state=seed)
    params.update(cfg.get("light_grid", {}).get("xgboost", {}))
    return XGBClassifier(**params)


def _lgbm(seed: int, cfg: dict):
    from lightgbm import LGBMClassifier

    params = dict(n_estimators=200, max_depth=-1, num_leaves=31,
                  learning_rate=0.1, subsample=0.9, colsample_bytree=0.9,
                  n_jobs=2, verbose=-1, random_state=seed)
    params.update(cfg.get("light_grid", {}).get("lightgbm", {}))
    return LGBMClassifier(**params)


def _mlp(seed: int, cfg: dict):
    from sklearn.neural_network import MLPClassifier

    params = dict(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-4,
                  max_iter=300, early_stopping=True, n_iter_no_change=10,
                  random_state=seed)
    params.update(cfg.get("light_grid", {}).get("mlp", {}))
    return MLPClassifier(**params)


def _ft_transformer(seed: int, cfg: dict):  # pragma: no cover - optional dep
    raise NotImplementedError(
        "FT-Transformer requires an optional dep (rtdl / pytorch-tabular). "
        "Marked unavailable; cells emit 'N/A (unavailable)'."
    )


_TABPFN_AUTHED = False


def _tabpfn(seed: int, cfg: dict):  # pragma: no cover - optional dep / cloud
    """TabPFN.

    Preferred path: the LOCAL open-weights package (``tabpfn``), with the
    checkpoint pinned explicitly (cfg ``tabpfn_model_path``, default: the v3
    default classifier) so the executed model is version-fixed, recorded in
    the environment, and runs offline. Downloading the weights requires a
    one-time PriorLabs licence acceptance and a TABPFN_TOKEN; inference
    afterwards needs no network.

    Fallback: the PriorLabs cloud client (``tabpfn_client``), where
    ``model_path="auto"`` defers model selection to the service (the pinned
    0.3.1 client supports v2/v2.5/v2.6/v3 checkpoints). The June 2026 run
    that produced the original cached responses was served TabPFN v3.

    Cloud auth: once per process, token from cfg['tabpfn_token'] or the
    TABPFN_TOKEN env var (obtain via `tabpfn_client.get_access_token()`).
    """
    if _has("tabpfn"):
        from tabpfn import TabPFNClassifier as LocalTabPFN

        return LocalTabPFN(
            model_path=cfg.get("tabpfn_model_path",
                               "tabpfn-v3-classifier-v3_default.ckpt"),
            device=cfg.get("tabpfn_device", "auto"),
            random_state=seed,
        )
    global _TABPFN_AUTHED
    import tabpfn_client

    if not _TABPFN_AUTHED:
        tok = cfg.get("tabpfn_token") or os.environ.get("TABPFN_TOKEN")
        if tok:
            tabpfn_client.set_access_token(tok.strip())
        _TABPFN_AUTHED = True
    from tabpfn_client import TabPFNClassifier

    return TabPFNClassifier()


REGISTRY: dict[str, ModelSpec] = {
    "xgboost":  ModelSpec("xgboost",  "gbdt", None,    _xgb,  True,  False),
    "lightgbm": ModelSpec("lightgbm", "gbdt", None,    _lgbm, True,  False),
    "mlp":      ModelSpec("mlp",      "net",  None,    _mlp,  False, True),
    "ft_transformer": ModelSpec("ft_transformer", "net", "rtdl_revisiting_models",
                                _ft_transformer, True, True),
    # TabPFN inference is deterministic given the pinned checkpoint/seed ->
    # stochastic=False (also avoids 3x redundant cloud calls on the fallback).
    "tabpfn":   ModelSpec("tabpfn",   "tabpfn", "tabpfn|tabpfn_client", _tabpfn, False, False),
}


def family_of(name: str) -> str:
    return REGISTRY[name].family


def make_estimator(name: str, seed: int, cfg: dict):
    spec = REGISTRY[name]
    return spec.factory(seed, cfg)


# --------------------------------------------------------------------------- #
# Uniform weighted fitting
# --------------------------------------------------------------------------- #
def _weighted_resample_indices(weights: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic weighted bootstrap to the same N (for estimators without
    native sample_weight support, e.g. MLP)."""
    w = np.asarray(weights, dtype=float)
    w = np.clip(w, 0, None)
    total = w.sum()
    if total <= 0:
        return np.arange(len(w))
    p = w / total
    rng = np.random.default_rng(seed)
    return rng.choice(len(w), size=len(w), replace=True, p=p)


def fit_estimator(est, X, y, *, sample_weight=None, supports_sw: bool, seed: int,
                  force_resample: bool = False):
    """Fit `est`, honouring sample weights uniformly across architectures.

    If ``force_resample`` (used by the 'oversample' imbalance config), weights
    are always realised via integer weighted resampling, even for estimators
    that natively accept sample weights.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    if sample_weight is None:
        est.fit(X, y)
        return est
    if supports_sw and not force_resample:
        est.fit(X, y, sample_weight=np.asarray(sample_weight, dtype=float))
        return est
    idx = _weighted_resample_indices(sample_weight, seed)
    est.fit(X[idx], y[idx])
    return est


class ResampleWeightedEstimator:
    """sklearn-compatible adapter giving any estimator `sample_weight` support
    via deterministic weighted resampling.

    fairlearn's reductions (ExponentiatedGradient) require the base estimator to
    accept ``sample_weight``; ``MLPClassifier`` does not. Wrapping it here lets
    the SAME in-processing method run across every architecture.
    """

    def __init__(self, base_factory, seed: int = 0):
        self._base_factory = base_factory
        self._seed = seed
        self.estimator_ = None

    def get_params(self, deep=True):
        return {"base_factory": self._base_factory, "seed": self._seed}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, f"_{k}", v)
        return self

    def fit(self, X, y, sample_weight=None):
        from sklearn.base import clone

        self.estimator_ = self._base_factory()
        X = np.asarray(X)
        y = np.asarray(y)
        if sample_weight is None:
            self.estimator_.fit(X, y)
        else:
            idx = _weighted_resample_indices(sample_weight, self._seed)
            self.estimator_.fit(X[idx], y[idx])
        # Expose fitted attributes fairlearn/captum may look for.
        self.classes_ = getattr(self.estimator_, "classes_", np.unique(y))
        return self

    def predict(self, X):
        return self.estimator_.predict(np.asarray(X))

    def predict_proba(self, X):
        return self.estimator_.predict_proba(np.asarray(X))


def predict_scores(est, X) -> np.ndarray:
    """Return P(y=1) as a 1-D array, robust to estimators lacking predict_proba."""
    X = np.asarray(X)
    if hasattr(est, "predict_proba"):
        proba = est.predict_proba(X)
        return np.asarray(proba)[:, 1]
    if hasattr(est, "decision_function"):
        z = np.asarray(est.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-z))
    return np.asarray(est.predict(X), dtype=float)
