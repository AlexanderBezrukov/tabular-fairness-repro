"""Brittleness protocol orchestration.

For each (dataset, architecture, method) we evaluate over ``n_splits`` stratified
shuffle-splits with FIXED seeds (0..n_splits-1), so the splits are identical
across methods (paired comparison). Stochastic models/methods are averaged over
``init_seeds``. Every metric for every run is stored.

Derived quantities
-------------------
- ``dispersion``               : IQR across splits of each fairness metric.
- ``rank_instability``         : per (dataset, method) fraction of splits whose
                                 per-split rank (by DP-diff, lower=better) differs
                                 from the method's aggregate (median) rank. The
                                 dataset-level mean Kendall-tau of per-split
                                 rankings vs the aggregate ranking is also recorded.
- ``preprocessing_sensitivity``: std of each metric across the documented
                                 preprocessing configs, split fixed, averaged
                                 over splits.

Results are cached per cell (resumable). Infeasible cells are recorded with an
explicit status ("structural" / "unavailable"), never silently skipped.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from sklearn.model_selection import StratifiedShuffleSplit

from . import datasets as D
from . import detection as Det
from . import metrics as Met
from . import mitigation as Mit
from . import models as Mdl
from . import preprocessing as Pre
from .seeding import derive_seed, set_global_seed


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def make_splits(y, n_splits: int, test_size: float):
    """One stratified shuffle-split per seed 0..n_splits-1 (fixed across methods)."""
    y = np.asarray(y)
    splits = []
    for seed in range(n_splits):
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size,
                                     random_state=seed)
        tr, te = next(sss.split(np.zeros(len(y)), y))
        splits.append((seed, tr, te))
    return splits


# --------------------------------------------------------------------------- #
# Cell cache
# --------------------------------------------------------------------------- #
class CellCache:
    def __init__(self, cache_dir: str):
        self.dir = os.path.join(cache_dir, "cells")
        os.makedirs(self.dir, exist_ok=True)

    @staticmethod
    def key(parts: dict) -> str:
        blob = json.dumps(parts, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:24]

    def get(self, key):
        path = os.path.join(self.dir, key + ".json")
        if os.path.exists(path):
            with open(path) as fh:
                return json.load(fh)
        return None

    def put(self, key, value):
        path = os.path.join(self.dir, key + ".json")
        with open(path, "w") as fh:
            json.dump(value, fh)


# --------------------------------------------------------------------------- #
# One cell: (dataset, arch, method, split, preproc) — averaged over init seeds
# --------------------------------------------------------------------------- #
def _preprocess(X, tr, te, meta, encoding):
    ct = Pre.build_transformer(meta.categorical_cols, meta.numeric_cols,
                               encoding).fit(X.iloc[tr])
    Xtr = np.asarray(ct.transform(X.iloc[tr]), dtype=float)
    Xte = np.asarray(ct.transform(X.iloc[te]), dtype=float)
    return ct, Xtr, Xte


def evaluate_cell(X, y, sensitive, meta, arch, method_name, split, preproc, cfg):
    """Run one cell; returns (status, metrics_dict).

    status in {"ok", "structural", "unavailable", "error"}.
    metrics averaged (median) over init seeds for stochastic methods/models.
    """
    seed_split, tr, te = split
    spec = Mit.get(method_name)
    mspec = Mdl.REGISTRY[arch]
    family = mspec.family

    # Architecture availability (optional model dep).
    if not mspec.available:
        return "unavailable", {k: float("nan") for k in Met.METRIC_KEYS}
    # Structural feasibility of method for this family.
    if not spec.feasible_for(family):
        return "structural", {k: float("nan") for k in Met.METRIC_KEYS}
    # Optional method dependency.
    if not spec.available:
        return "unavailable", {k: float("nan") for k in Met.METRIC_KEYS}

    ct, Xtr, Xte = _preprocess(X, tr, te, meta, preproc.encoding)

    # TabPFN is applicable ONLY to datasets at/below its size limits. A dataset
    # whose (train rows, encoded features) exceed the caps is structurally
    # out of scope for TabPFN -> N/A (structural), never attempted.
    if family == "tabpfn":
        row_cap = int(cfg.get("tabpfn_row_cap", 10000))
        feat_cap = int(cfg.get("tabpfn_feat_cap", 100))
        if Xtr.shape[0] > row_cap or Xtr.shape[1] > feat_cap:
            return "structural", {k: float("nan") for k in Met.METRIC_KEYS}

    ytr = y.iloc[tr].to_numpy()
    yte = y.iloc[te].to_numpy()
    prim = meta.primary_sensitive
    s_tr = sensitive[prim].iloc[tr].to_numpy()
    s_te = sensitive[prim].iloc[te].to_numpy()
    all_sens_te = {k: v.iloc[te].to_numpy() for k, v in sensitive.items()}
    base_w = Pre.imbalance_weights(ytr, preproc.imbalance)
    force_rs = Pre.force_resample(preproc.imbalance)

    # Oversample: resample the TRAINING DATA at the cell level so that every
    # method — including in-processing ones with their own internal weighting —
    # sees the same balanced distribution.  After resampling, set base_w=1 and
    # force_resample=False so methods that natively support sample_weight don't
    # double-apply the correction.
    if force_rs:
        # B1 fix (author-approved 2026-07-16): Python's salted hash() made this
        # seed process-dependent; derive_seed is stable across processes.
        rs_seed = derive_seed("oversample", seed_split)
        idx = Mdl._weighted_resample_indices(base_w, rs_seed)
        Xtr = Xtr[idx]
        ytr = ytr[idx]
        s_tr = s_tr[idx]
        base_w = np.ones(len(ytr), dtype=float)
        force_rs = False

    init_seeds = cfg.get("init_seeds", [0]) if (mspec.stochastic or
                 method_name in {"adversarial"}) else [0]

    per_init = []
    for init in init_seeds:
        seed = abs(hash((seed_split, init))) % (2 ** 31)
        set_global_seed(seed)
        ctx = Mit.FitCtx(
            arch=arch, family=family,
            make_estimator=lambda s, a=arch: Mdl.make_estimator(a, s, cfg),
            supports_sw=mspec.supports_sample_weight,
            Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, s_tr=s_tr, s_te=s_te,
            base_w=base_w, force_resample=force_rs, seed=seed, cfg=cfg,
        )
        y_pred, y_score = spec.runner(ctx)
        per_init.append(Met.compute_all(yte, y_pred, y_score, s_te, all_sens_te))

    # median over init seeds
    agg = {k: float(np.nanmedian([d[k] for d in per_init])) for k in Met.METRIC_KEYS}
    return "ok", agg


# --------------------------------------------------------------------------- #
# Full experiment
# --------------------------------------------------------------------------- #
def run_experiment(cfg, log=print):
    datasets = cfg["datasets"]
    archs = cfg["architectures"]
    methods = cfg["methods"]
    preprocs = [Pre.PreprocConfig(**pc) for pc in cfg["preprocessing_configs"]]
    primary_pp = next(p for p in preprocs if p.name == cfg["primary_preprocessing"])
    extra_pps = [p for p in preprocs if p.name != primary_pp.name]
    ps_nsplits = cfg.get("preprocessing_sensitivity_n_splits", 0)

    cache = CellCache(cfg["cache_dir"])
    rows = []                # canonical per-run rows (primary preproc)
    pp_rows = []             # preprocessing-sweep rows (all configs)
    feasibility_runtime = {} # programmatic structural assertions per dataset
    t_start = time.time()
    cell_times = []

    for ds_name in datasets:
        log(f"[dataset] loading {ds_name} ...")
        try:
            X, y, sensitive, meta = D.load(ds_name, cfg)
        except Exception as exc:
            log(f"  !! skipping {ds_name}: {exc}")
            continue
        splits = make_splits(y, cfg["n_splits"], cfg["test_size"])
        log(f"  {ds_name}: X{X.shape} primary={meta.primary_sensitive} "
            f"splits={len(splits)}")

        # --- programmatic detection feasibility (once per dataset) -----------
        feasibility_runtime[ds_name] = _detection_feasibility(
            X, y, sensitive, meta, primary_pp, cfg, log)

        for arch in archs:
            for split in splits:
                seed_split = split[0]
                run_pps = [primary_pp]
                if seed_split < ps_nsplits:
                    run_pps = preprocs            # all configs on these splits
                for pp in run_pps:
                    for method in methods:
                        kparts = dict(ds=ds_name, arch=arch, method=method,
                                      split=int(seed_split), pp=pp.name,
                                      cfg=_cfg_fingerprint(cfg))
                        ck = cache.key(kparts)
                        cached = cache.get(ck)
                        if cached is None:
                            t0 = time.time()
                            try:
                                status, mm = evaluate_cell(
                                    X, y, sensitive, meta, arch, method, split, pp, cfg)
                            except Exception as exc:
                                status, mm = "error", {k: float("nan") for k in Met.METRIC_KEYS}
                                log(f"    ERROR {ds_name}/{arch}/{method}/s{seed_split}/{pp.name}: "
                                    f"{type(exc).__name__}: {str(exc)[:100]}")
                            dt = time.time() - t0
                            cached = {"status": status, "metrics": mm, "runtime_s": dt}
                            cache.put(ck, cached)
                            cell_times.append(dt)
                        row = dict(dataset=ds_name, arch=arch, method=method,
                                   split=int(seed_split), preproc=pp.name,
                                   status=cached["status"], runtime_s=cached["runtime_s"],
                                   **cached["metrics"])
                        if pp.name == primary_pp.name:
                            rows.append(row)
                        pp_rows.append(row)
            log(f"  done {ds_name}/{arch}  (elapsed {time.time()-t_start:.0f}s)")

    raw = pd.DataFrame(rows)
    raw_pp = pd.DataFrame(pp_rows)
    total = time.time() - t_start
    log(f"[runtime] total {total:.0f}s over {len(cell_times)} fresh cells "
        f"(mean {np.mean(cell_times) if cell_times else 0:.2f}s/cell; "
        f"{len(rows)+len(pp_rows)-len(rows)} cached reused)")
    return {
        "raw": raw,
        "raw_pp": raw_pp,
        "feasibility_runtime": feasibility_runtime,
        "total_runtime_s": total,
    }


def _detection_feasibility(X, y, sensitive, meta, pp, cfg, log):
    """Fit a GBDT and a net on one split and record the structural assertions."""
    try:
        splits = make_splits(y, 1, cfg["test_size"])
        _, tr, te = splits[0]
        ct, Xtr, _ = _preprocess(X, tr, te, meta, pp.encoding)
        ytr = y.iloc[tr].to_numpy()
        set_global_seed(cfg.get("global_seed", 0))
        gb = Mdl.make_estimator("xgboost", 0, cfg)
        Mdl.fit_estimator(gb, Xtr, ytr, supports_sw=True, seed=0)
        mlp = Mdl.make_estimator("mlp", 0, cfg)
        Mdl.fit_estimator(mlp, Xtr, ytr, supports_sw=False, seed=0)
        out = Det.assert_structural_feasibility(gb, mlp, Xtr)
        log(f"  [feasibility] {meta.name}: {out}")
        return out
    except Exception as exc:  # pragma: no cover
        log(f"  [feasibility] {meta.name}: ERROR {exc}")
        return {}


def _cfg_fingerprint(cfg) -> str:
    """Config fields that affect a cell's numeric result (for cache keys)."""
    keys = ["test_size", "init_seeds", "subsample_cap", "global_seed",
            "light_grid", "dir_repair_level", "adversary_alpha",
            "adversary_epochs", "expgrad_max_iter", "acs_state", "acs_year"]
    sub = {k: cfg.get(k) for k in keys}
    return hashlib.sha256(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Derived quantities
# --------------------------------------------------------------------------- #
def _iqr(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return float("nan")
    return float(np.subtract(*np.percentile(x, [75, 25])))


def aggregate_performance(raw: pd.DataFrame) -> pd.DataFrame:
    """median (IQR) per (dataset, arch, method) over splits, status='ok' only."""
    ok = raw[raw["status"] == "ok"]
    out = []
    grp = ok.groupby(["dataset", "arch", "method"])
    for (ds, arch, method), g in grp:
        rec = dict(dataset=ds, arch=arch, method=method, n_splits=len(g))
        for k in Met.METRIC_KEYS:
            rec[f"{k}_median"] = float(np.nanmedian(g[k]))
            rec[f"{k}_iqr"] = _iqr(g[k])
        out.append(rec)
    # Carry status markers for infeasible (dataset,arch,method) so the table can
    # show N/A (structural)/(unavailable).
    markers = (raw[raw["status"] != "ok"]
               .groupby(["dataset", "arch", "method"])["status"]
               .agg(lambda s: s.mode().iat[0] if len(s) else "error")
               .reset_index())
    return pd.DataFrame(out), markers


def compute_brittleness(raw: pd.DataFrame, raw_pp: pd.DataFrame) -> pd.DataFrame:
    """Per (dataset, method) brittleness, aggregated across architectures."""
    ok = raw[raw["status"] == "ok"]
    records = []

    # rank_instability (per dataset, arch) by DP-diff, then aggregate to method.
    rank_frac = {}   # (dataset, method) -> list of fracs over archs
    kendall = {}     # dataset -> list of taus over (arch)
    for (ds, arch), g in ok.groupby(["dataset", "arch"]):
        piv = g.pivot_table(index="split", columns="method", values="dp_diff")
        if piv.shape[1] < 2 or piv.shape[0] < 2:
            continue
        # lower dp_diff = better -> rank ascending
        per_split_rank = piv.rank(axis=1, method="min")
        agg_rank = piv.median(axis=0).rank(method="min")
        for method in piv.columns:
            diffs = (per_split_rank[method] != agg_rank[method]).mean()
            rank_frac.setdefault((ds, method), []).append(float(diffs))
        # mean Kendall-tau of each split's ranking vs aggregate ranking
        taus = []
        for _, srow in per_split_rank.iterrows():
            tau = kendalltau(srow.values, agg_rank.reindex(srow.index).values).statistic
            if not np.isnan(tau):
                taus.append(tau)
        if taus:
            kendall.setdefault(ds, []).append(float(np.mean(taus)))

    # preprocessing_sensitivity: std across preproc configs, split fixed, mean over splits.
    pp_ok = raw_pp[raw_pp["status"] == "ok"]
    psens = {}   # (dataset, method) -> value (averaged over arch)
    for (ds, arch, method), g in pp_ok.groupby(["dataset", "arch", "method"]):
        # need >1 preproc per split to have a std
        stds = []
        for split, gs in g.groupby("split"):
            if gs["preproc"].nunique() < 2:
                continue
            per_metric_std = [np.nanstd(gs[k].values, ddof=0) for k in
                              ["dp_diff", "eo_diff", "calib_ece", "di_ratio", "worst_subgroup"]]
            stds.append(np.nanmean(per_metric_std))
        if stds:
            psens.setdefault((ds, method), []).append(float(np.nanmean(stds)))

    # dispersion(DP), dispersion(EO) per (dataset, method) aggregated over arch (median).
    for (ds, method), g in ok.groupby(["dataset", "method"]):
        disp_dp = np.nanmedian([_iqr(gg["dp_diff"]) for _, gg in g.groupby("arch")])
        disp_eo = np.nanmedian([_iqr(gg["eo_diff"]) for _, gg in g.groupby("arch")])
        ri = float(np.nanmean(rank_frac.get((ds, method), [np.nan])))
        ps = float(np.nanmean(psens.get((ds, method), [np.nan])))
        records.append(dict(dataset=ds, method=method,
                            dispersion_dp=float(disp_dp), dispersion_eo=float(disp_eo),
                            rank_instability=ri, preprocessing_sensitivity=ps))
    bdf = pd.DataFrame(records)
    kendall_ds = {k: float(np.nanmean(v)) for k, v in kendall.items()}
    return bdf, kendall_ds


def compute_disagreement(raw: pd.DataFrame) -> pd.DataFrame:
    """Per method: median signed Δ on each axis relative to the unconstrained
    baseline, paired by (dataset, arch, split). Shows a method improving one
    axis while worsening another."""
    ok = raw[raw["status"] == "ok"].copy()
    axes = ["dp_diff", "eo_diff", "calib_ece", "di_ratio", "worst_subgroup"]
    base = ok[ok["method"] == "unconstrained"].set_index(
        ["dataset", "arch", "split"])[axes]
    records = []
    for method, g in ok.groupby("method"):
        if method == "unconstrained":
            continue
        gi = g.set_index(["dataset", "arch", "split"])
        common = gi.index.intersection(base.index)
        if len(common) == 0:
            continue
        delta = gi.loc[common, axes] - base.loc[common, axes]
        rec = {"method": method, "n": int(len(common))}
        for a in axes:
            rec[f"d_{a}"] = float(np.nanmedian(delta[a]))
        records.append(rec)
    return pd.DataFrame(records)
