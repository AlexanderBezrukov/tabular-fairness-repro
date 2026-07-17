"""Regenerate raw outputs + the four LaTeX tables from the CACHE ONLY.

No model fitting and no cloud calls: every (dataset, arch, method, split,
preproc) cell is read from the per-cell cache. Cells that were never computed
(e.g. a cloud run interrupted by credit exhaustion) are recorded with status
``not_run`` and rendered as ``N/A (pending)`` -- honest, never faked.

Detection-feasibility assertions are recomputed locally (XGBoost + MLP only,
no cloud) so the feasibility matrix keeps its runtime-verified daggers.

Usage:  python -m repro.finalize --config config/smoke.yaml
"""
from __future__ import annotations

import argparse
import os
import warnings

warnings.filterwarnings("ignore")

import pandas as pd
import yaml

from . import experiments as Exp
from . import latex as Latex
from . import datasets as D


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/smoke.yaml")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))

    cache = Exp.CellCache(cfg["cache_dir"])
    fp = Exp._cfg_fingerprint(cfg)
    from repro import preprocessing as Pre
    preprocs = [Pre.PreprocConfig(**pc) for pc in cfg["preprocessing_configs"]]
    primary = next(p for p in preprocs if p.name == cfg["primary_preprocessing"])
    ps_n = cfg.get("preprocessing_sensitivity_n_splits", 0)

    rows, pp_rows = [], []
    feasibility_runtime = {}
    counts = {"ok": 0, "structural": 0, "unavailable": 0, "error": 0, "not_run": 0}

    for ds in cfg["datasets"]:
        try:
            X, y, sensitive, meta = D.load(ds, cfg)
            feasibility_runtime[ds] = Exp._detection_feasibility(
                X, y, sensitive, meta, primary, cfg, log=lambda *a, **k: None)
        except Exception as exc:
            print(f"  (skip detection feasibility for {ds}: {exc})")

        for arch in cfg["architectures"]:
            for split in range(cfg["n_splits"]):
                run_pps = preprocs if split < ps_n else [primary]
                for pp in run_pps:
                    for method in cfg["methods"]:
                        k = cache.key(dict(ds=ds, arch=arch, method=method,
                                           split=int(split), pp=pp.name, cfg=fp))
                        cached = cache.get(k)
                        if cached is None:
                            # A cell that was never computed: if the method is
                            # structurally infeasible for this arch family it is
                            # 'structural' regardless of the run; otherwise it is
                            # genuinely pending (run stopped before reaching it).
                            from . import mitigation as Mit, models as Mdl
                            fam = Mdl.family_of(arch)
                            status = ("structural"
                                      if not Mit.get(method).feasible_for(fam)
                                      else "not_run")
                            metrics = {m: float("nan") for m in
                                       __import__("repro.metrics", fromlist=["METRIC_KEYS"]).METRIC_KEYS}
                            rt = 0.0
                        else:
                            status = cached["status"]
                            metrics = cached["metrics"]
                            rt = cached.get("runtime_s", 0.0)
                        counts[status] = counts.get(status, 0) + 1
                        row = dict(dataset=ds, arch=arch, method=method,
                                   split=int(split), preproc=pp.name,
                                   status=status, runtime_s=rt, **metrics)
                        if pp.name == primary.name:
                            rows.append(row)
                        pp_rows.append(row)

    raw = pd.DataFrame(rows)
    raw_pp = pd.DataFrame(pp_rows)

    results_dir = cfg.get("results_dir", "results")
    tables_dir = os.path.join(results_dir, "tables")
    raw_dir = os.path.join(results_dir, "raw")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(raw_dir, exist_ok=True)
    raw.to_parquet(os.path.join(raw_dir, "runs.parquet"), index=False)
    raw_pp.to_parquet(os.path.join(raw_dir, "runs_preproc.parquet"), index=False)

    perf, markers = Exp.aggregate_performance(raw)
    brit, kendall_ds = Exp.compute_brittleness(raw, raw_pp)
    dis = Exp.compute_disagreement(raw)
    Latex.emit_all({"feasibility_runtime": feasibility_runtime, "raw": raw},
                   perf, markers, brit, kendall_ds, dis, cfg, tables_dir)

    print(f"[finalize] rows={len(raw)} pp_rows={len(raw_pp)}")
    print(f"[finalize] cell statuses: {counts}")
    print(f"[finalize] wrote 4 tables to {tables_dir} and parquet to {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
