"""Mitigation methods: run only feasible methods; never fake an infeasible one.

Each method is described by a :class:`MethodSpec` declaring its stage, the
architecture families it is feasible for, and any optional dependency. The
runner takes a :class:`FitCtx` (already-preprocessed train/test matrices,
sensitive labels, a base-estimator factory, sample weights, seed) and returns
``(y_pred, y_score)`` on the test set.

Feasibility outcomes:
- structurally infeasible for a family  -> "N/A (structural)"  (never attempted)
- feasible but optional dep missing      -> "N/A (unavailable)" (logged)

Library implementations are used throughout (AIF360, fairlearn). The only
hand-written model is the small PyTorch adversarial debiaser (the protocol
explicitly asks us NOT to use AIF360's TF1 version); it is a standard
predictor+adversary with gradient reversal, not a novel method.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from . import models as Mdl

ALL = "all"


# --------------------------------------------------------------------------- #
@dataclass
class FitCtx:
    arch: str
    family: str
    make_estimator: Callable[[int], object]   # seed -> fresh estimator
    supports_sw: bool
    Xtr: np.ndarray
    ytr: np.ndarray
    Xte: np.ndarray
    yte: np.ndarray
    s_tr: np.ndarray            # primary sensitive (train)
    s_te: np.ndarray            # primary sensitive (test)
    base_w: np.ndarray          # imbalance base weights (train)
    force_resample: bool
    seed: int
    cfg: dict


@dataclass
class MethodSpec:
    name: str
    stage: str                  # baseline | pre | in | post
    families: object            # "all" or set[str]
    requires: Optional[str]     # optional dependency module, or None
    runner: Callable[["FitCtx"], tuple]

    def feasible_for(self, family: str) -> bool:
        return self.families == ALL or family in self.families

    @property
    def available(self) -> bool:
        if self.requires is None:
            return True
        import importlib.util
        return importlib.util.find_spec(self.requires) is not None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _predict(est, X):
    score = Mdl.predict_scores(est, X)
    pred = (score >= 0.5).astype(int)
    return pred, score


def _fit_base(ctx: FitCtx, sample_weight):
    est = ctx.make_estimator(ctx.seed)
    Mdl.fit_estimator(est, ctx.Xtr, ctx.ytr, sample_weight=sample_weight,
                      supports_sw=ctx.supports_sw, seed=ctx.seed,
                      force_resample=ctx.force_resample)
    return est


def _binary_label_dataset(X, y, s, sname="s", lname="y"):
    """Build an AIF360 BinaryLabelDataset from arrays."""
    from aif360.datasets import BinaryLabelDataset

    df = pd.DataFrame(np.asarray(X))
    df.columns = [f"f{i}" for i in range(df.shape[1])]
    df[sname] = np.asarray(s)
    df[lname] = np.asarray(y)
    return BinaryLabelDataset(
        df=df, label_names=[lname], protected_attribute_names=[sname],
        favorable_label=1, unfavorable_label=0,
    )


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def run_unconstrained(ctx: FitCtx):
    est = _fit_base(ctx, ctx.base_w)
    return _predict(est, ctx.Xte)


def run_data_centric(ctx: FitCtx):
    """Baseline (b): data craft — AIF360 Reweighing weights combined with
    class-balanced weighting — fed to the base estimator, NO in-processing
    constraint. Tests whether careful data handling rivals complex methods."""
    from repro.preprocessing import imbalance_weights

    rw = _reweighing_weights(ctx)
    balanced = imbalance_weights(ctx.ytr, "class_weight")
    w = rw * balanced
    est = _fit_base_with_weight(ctx, w)
    return _predict(est, ctx.Xte)


# --------------------------------------------------------------------------- #
# Pre-processing
# --------------------------------------------------------------------------- #
def _reweighing_weights(ctx: FitCtx) -> np.ndarray:
    from aif360.algorithms.preprocessing import Reweighing

    ds = _binary_label_dataset(ctx.Xtr, ctx.ytr, ctx.s_tr)
    priv = [{"s": 1}]
    unpriv = [{"s": 0}]
    rw = Reweighing(unprivileged_groups=unpriv, privileged_groups=priv)
    out = rw.fit_transform(ds)
    return out.instance_weights.ravel()


def _fit_base_with_weight(ctx: FitCtx, w):
    est = ctx.make_estimator(ctx.seed)
    Mdl.fit_estimator(est, ctx.Xtr, ctx.ytr, sample_weight=w,
                      supports_sw=ctx.supports_sw, seed=ctx.seed,
                      force_resample=ctx.force_resample)
    return est


def run_reweighing(ctx: FitCtx):
    w = _reweighing_weights(ctx) * ctx.base_w
    est = _fit_base_with_weight(ctx, w)
    return _predict(est, ctx.Xte)


def run_disparate_impact_remover(ctx: FitCtx):
    """AIF360 DisparateImpactRemover repairs feature distributions w.r.t. the
    protected attribute. Fit-transform applied per split; the protected column
    is dropped before fitting the estimator (repaired features only)."""
    from aif360.algorithms.preprocessing import DisparateImpactRemover

    level = float(ctx.cfg.get("dir_repair_level", 1.0))
    ds_tr = _binary_label_dataset(ctx.Xtr, ctx.ytr, ctx.s_tr)
    ds_te = _binary_label_dataset(ctx.Xte, ctx.yte, ctx.s_te)
    dir_ = DisparateImpactRemover(repair_level=level, sensitive_attribute="s")
    rep_tr = dir_.fit_transform(ds_tr)
    rep_te = dir_.fit_transform(ds_te)
    # Drop the protected column (last feature index) -> repaired features only.
    sidx = rep_tr.feature_names.index("s")
    Xtr = np.delete(rep_tr.features, sidx, axis=1)
    Xte = np.delete(rep_te.features, sidx, axis=1)

    est = ctx.make_estimator(ctx.seed)
    Mdl.fit_estimator(est, Xtr, ctx.ytr, sample_weight=ctx.base_w,
                      supports_sw=ctx.supports_sw, seed=ctx.seed,
                      force_resample=ctx.force_resample)
    return _predict(est, Xte)


# --------------------------------------------------------------------------- #
# In-processing — fairlearn reductions (all archs)
# --------------------------------------------------------------------------- #
def _expgrad(ctx: FitCtx, constraint):
    from fairlearn.reductions import ExponentiatedGradient

    # Base estimator must accept sample_weight; wrap nets that don't.
    if ctx.supports_sw:
        base = ctx.make_estimator(ctx.seed)
    else:
        base = Mdl.ResampleWeightedEstimator(
            lambda: ctx.make_estimator(ctx.seed), seed=ctx.seed)

    eg = ExponentiatedGradient(estimator=base, constraints=constraint,
                               max_iter=int(ctx.cfg.get("expgrad_max_iter", 20)))
    eg.fit(ctx.Xtr, ctx.ytr, sensitive_features=ctx.s_tr)

    # Deterministic expected score from the ensemble (weights_ x predictors_).
    score = _reduction_expected_score(eg, ctx.Xte)
    pred = (score >= 0.5).astype(int)
    return pred, score


def _reduction_expected_score(eg, X) -> np.ndarray:
    X = np.asarray(X)
    preds = getattr(eg, "predictors_", None)
    weights = getattr(eg, "weights_", None)
    if preds is None or weights is None:
        # Fall back to the (randomized) predict.
        return np.asarray(eg.predict(X), dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
    acc = np.zeros(len(X), dtype=float)
    for wt, p in zip(w, preds):
        if wt == 0:
            continue
        acc += wt * Mdl.predict_scores(p, X)
    return acc


def run_expgrad_dp(ctx: FitCtx):
    from fairlearn.reductions import DemographicParity
    return _expgrad(ctx, DemographicParity())


def run_expgrad_eo(ctx: FitCtx):
    from fairlearn.reductions import EqualizedOdds
    return _expgrad(ctx, EqualizedOdds())


# --------------------------------------------------------------------------- #
# In-processing — FairGBM (GBDT only, optional dep)
# --------------------------------------------------------------------------- #
def _adafair_python(cfg) -> str:
    """Path to the isolated sklearn<1.4 interpreter that can run AdaFair 0.1.5."""
    import os
    cand = (cfg.get("adafair_python") or os.environ.get("ADAFAIR_PYTHON")
            or os.path.join(".venv_adafair", "bin", "python"))
    return cand


def run_adafair(ctx: FitCtx):
    """AdaFair (Iosifidis & Ntoutsi, 2019), the genuine `adafair` package, run in
    an isolated sklearn<1.4 venv via a subprocess bridge (the main env's
    scikit-learn >=1.6 removed the pre-1.4 AdaBoost internals AdaFair relies on).
    We do NOT patch the vendored package, to keep the reproduction faithful.
    GBDT family; protected attribute passed as saIndex/saValue=0 (unprivileged)."""
    import os
    import subprocess
    import tempfile

    py = _adafair_python(ctx.cfg)
    if not os.path.exists(py):
        raise RuntimeError(
            f"AdaFair isolated interpreter not found at {py!r}. Create it with a "
            f"sklearn<1.4 venv (see REPRODUCE.md) or set cfg['adafair_python'].")

    bridge = os.path.join(os.path.dirname(__file__), "adafair_bridge.py")
    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "in.npz")
        out_p = os.path.join(td, "out.npz")
        np.savez(in_p, Xtr=np.asarray(ctx.Xtr, float), ytr=np.asarray(ctx.ytr, int),
                 s_tr=np.asarray(ctx.s_tr, int), Xte=np.asarray(ctx.Xte, float),
                 s_te=np.asarray(ctx.s_te, int), seed=int(ctx.seed),
                 n_estimators=int(ctx.cfg.get("adafair_n_estimators", 200)))
        env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", OMP_NUM_THREADS="1")
        res = subprocess.run([py, bridge, in_p, out_p], capture_output=True,
                             text=True, env=env, timeout=1200)
        if res.returncode != 0 or not os.path.exists(out_p):
            raise RuntimeError(f"AdaFair bridge failed: {res.stderr[-400:]}")
        score = np.load(out_p)["score"]
    return (score >= 0.5).astype(int), score


def run_fairgbm(ctx: FitCtx):
    from fairgbm import FairGBMClassifier

    clf = FairGBMClassifier(n_estimators=200, random_state=ctx.seed,
                            constraint_type="FNR,FPR")
    clf.fit(ctx.Xtr, ctx.ytr, constraint_group=ctx.s_tr)
    score = Mdl.predict_scores(clf, ctx.Xte)
    return (score >= 0.5).astype(int), score


# --------------------------------------------------------------------------- #
# In-processing — adversarial debiasing (Net only, small PyTorch impl)
# --------------------------------------------------------------------------- #
def run_adversarial(ctx: FitCtx):
    import torch
    import torch.nn as nn

    from .seeding import set_global_seed
    set_global_seed(ctx.seed)

    Xtr = torch.tensor(np.asarray(ctx.Xtr, dtype=np.float32))
    ytr = torch.tensor(np.asarray(ctx.ytr, dtype=np.float32)).view(-1, 1)
    str_ = torch.tensor(np.asarray(ctx.s_tr, dtype=np.float32)).view(-1, 1)
    Xte = torch.tensor(np.asarray(ctx.Xte, dtype=np.float32))

    d = Xtr.shape[1]
    predictor = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))
    # Adversary sees the predicted logit AND the true label (standard
    # Zhang-Lemoine-Mitchell setup) to predict the protected attribute.
    adversary = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 1))
    opt_p = torch.optim.Adam(predictor.parameters(), lr=1e-2)
    opt_a = torch.optim.Adam(adversary.parameters(), lr=1e-2)
    bce = nn.BCEWithLogitsLoss()
    alpha = float(ctx.cfg.get("adversary_alpha", 0.5))
    epochs = int(ctx.cfg.get("adversary_epochs", 60))
    warmup = int(ctx.cfg.get("adversary_warmup", 15))

    for ep in range(epochs):
        # Warm up the predictor on the task alone so it does not collapse.
        if ep < warmup:
            opt_p.zero_grad()
            bce(predictor(Xtr), ytr).backward()
            opt_p.step()
            continue

        # Train adversary to predict s from (logit, label).
        logits = predictor(Xtr).detach()
        adv_in = torch.cat([logits, ytr], dim=1)
        opt_a.zero_grad()
        bce(adversary(adv_in), str_).backward()
        opt_a.step()

        # Train predictor: minimise task loss, maximise adversary loss.
        opt_p.zero_grad()
        logits = predictor(Xtr)
        task_loss = bce(logits, ytr)
        adv_loss = bce(adversary(torch.cat([logits, ytr], dim=1)), str_)
        (task_loss - alpha * adv_loss).backward()
        opt_p.step()

    predictor.eval()
    with torch.no_grad():
        score = torch.sigmoid(predictor(Xte)).cpu().numpy().ravel()
    return (score >= 0.5).astype(int), score


# --------------------------------------------------------------------------- #
# Post-processing — fairlearn ThresholdOptimizer (all archs)
# --------------------------------------------------------------------------- #
def _threshold(ctx: FitCtx, constraint):
    from fairlearn.postprocessing import ThresholdOptimizer

    base = _fit_base(ctx, ctx.base_w)        # base score for calibration column
    to = ThresholdOptimizer(estimator=base, constraints=constraint,
                            objective="balanced_accuracy_score",
                            predict_method="predict_proba", prefit=True)
    to.fit(ctx.Xtr, ctx.ytr, sensitive_features=ctx.s_tr)
    rng = np.random.RandomState(ctx.seed)
    pred = to.predict(ctx.Xte, sensitive_features=ctx.s_te, random_state=rng)
    # Calibration is measured on the BASE model's probabilities (post-processing
    # adjusts the decision, not the underlying score).
    score = Mdl.predict_scores(base, ctx.Xte)
    return np.asarray(pred, dtype=int), score


def run_threshold_dp(ctx: FitCtx):
    return _threshold(ctx, "demographic_parity")


def run_threshold_eo(ctx: FitCtx):
    return _threshold(ctx, "equalized_odds")


# --------------------------------------------------------------------------- #
# Post-processing — AIF360 CalibratedEqOdds (all archs)
# --------------------------------------------------------------------------- #
def run_calibrated_eqodds(ctx: FitCtx):
    from aif360.algorithms.postprocessing import CalibratedEqOddsPostprocessing

    base = _fit_base(ctx, ctx.base_w)
    s_tr = Mdl.predict_scores(base, ctx.Xtr)
    s_te = Mdl.predict_scores(base, ctx.Xte)

    priv = [{"s": 1}]
    unpriv = [{"s": 0}]

    ds_tr_true = _binary_label_dataset(ctx.Xtr, ctx.ytr, ctx.s_tr)
    ds_tr_pred = ds_tr_true.copy(deepcopy=True)
    ds_tr_pred.scores = s_tr.reshape(-1, 1)
    ds_tr_pred.labels = (s_tr >= 0.5).astype(int).reshape(-1, 1)

    ceo = CalibratedEqOddsPostprocessing(
        unprivileged_groups=unpriv, privileged_groups=priv,
        cost_constraint="weighted", seed=ctx.seed)
    ceo.fit(ds_tr_true, ds_tr_pred)

    ds_te_pred = _binary_label_dataset(ctx.Xte, ctx.yte, ctx.s_te)
    ds_te_pred.scores = s_te.reshape(-1, 1)
    ds_te_pred.labels = (s_te >= 0.5).astype(int).reshape(-1, 1)
    out = ceo.predict(ds_te_pred)
    pred = out.labels.ravel().astype(int)
    return pred, s_te


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
REGISTRY: dict[str, MethodSpec] = {
    "unconstrained":            MethodSpec("unconstrained", "baseline", ALL, None, run_unconstrained),
    "data_centric":             MethodSpec("data_centric", "baseline", ALL, None, run_data_centric),
    "reweighing":               MethodSpec("reweighing", "pre", ALL, None, run_reweighing),
    "disparate_impact_remover": MethodSpec("disparate_impact_remover", "pre", ALL, None, run_disparate_impact_remover),
    "expgrad_dp":               MethodSpec("expgrad_dp", "in", ALL, None, run_expgrad_dp),
    "expgrad_eo":               MethodSpec("expgrad_eo", "in", ALL, None, run_expgrad_eo),
    "fairgbm":                  MethodSpec("fairgbm", "in", {"gbdt"}, "fairgbm", run_fairgbm),
    "adafair":                  MethodSpec("adafair", "in", {"gbdt"}, "adafair", run_adafair),
    "adversarial":              MethodSpec("adversarial", "in", {"net"}, None, run_adversarial),
    "threshold_dp":             MethodSpec("threshold_dp", "post", ALL, None, run_threshold_dp),
    "threshold_eo":             MethodSpec("threshold_eo", "post", ALL, None, run_threshold_eo),
    "calibrated_eqodds":        MethodSpec("calibrated_eqodds", "post", ALL, None, run_calibrated_eqodds),
}


def get(name: str) -> MethodSpec:
    return REGISTRY[name]
