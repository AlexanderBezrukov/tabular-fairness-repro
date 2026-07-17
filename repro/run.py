"""Single entrypoint: ``python -m repro.run --config config/all.yaml``.

Config-driven, fully seeded, resumable (per-cell cache). Emits:
  - results/raw/runs.parquet            (one row per run)
  - results/tables/*.tex                (the four required tables)
  - results/figures/*.pdf               (optional boxplots)
  - environment.txt                     (resolved run environment)
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
import warnings

# Library-internal deprecation/runtime noise (fairlearn dtype, sklearn matmul on
# the IG attach-test path, aif360 optional-extra notices). Harmless; silenced so
# the run log stays readable. Real errors are still surfaced per cell.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import yaml

from . import __version__
from . import experiments as Exp
from . import latex as Latex
from .seeding import set_global_seed


def _load_cfg(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def _emit_environment(cfg, path="environment.txt"):
    lines = [
        f"repro version: {__version__}",
        f"python: {sys.version.replace(chr(10), ' ')}",
        f"executable: {sys.executable}",
        f"platform: {platform.platform()}",
        f"machine: {platform.machine()}",
        f"global_seed: {cfg.get('global_seed')}",
        f"n_splits: {cfg.get('n_splits')}  test_size: {cfg.get('test_size')}",
        f"init_seeds: {cfg.get('init_seeds')}",
        f"datasets: {cfg.get('datasets')}",
        f"architectures: {cfg.get('architectures')}",
        f"methods: {cfg.get('methods')}",
        "",
        "== pip freeze ==",
    ]
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                capture_output=True, text=True, timeout=120).stdout
    except Exception as exc:  # pragma: no cover
        freeze = f"(pip freeze failed: {exc})"
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n" + freeze)
    return path


def _maybe_figures(raw, cfg, fig_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    os.makedirs(fig_dir, exist_ok=True)
    ok = raw[raw["status"] == "ok"]
    for ds in cfg["datasets"]:
        sub = ok[ok["dataset"] == ds]
        if sub.empty:
            continue
        methods = [m for m in cfg["methods"] if m in set(sub["method"])]
        data = [sub[sub["method"] == m]["dp_diff"].dropna().values for m in methods]
        if not any(len(d) for d in data):
            continue
        fig, ax = plt.subplots(figsize=(max(4, len(methods) * 0.7), 3))
        ax.boxplot(data, labels=[Latex.METHOD_LABEL.get(m, m) for m in methods])
        ax.set_title(f"{Latex.DATASET_LABEL.get(ds, ds)}: DP-diff over splits")
        ax.set_ylabel("DP-diff")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"dp_diff_{ds}.pdf"))
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fairness reproducibility harness")
    ap.add_argument("--config", default="config/smoke.yaml")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="override config datasets subset")
    ap.add_argument("--architectures", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--emit-env-only", action="store_true",
                    help="write environment.txt for the current interpreter and exit")
    args = ap.parse_args(argv)

    if args.emit_env_only:
        print(_emit_environment({}))
        return 0

    cfg = _load_cfg(args.config)
    if args.datasets:
        cfg["datasets"] = args.datasets
    if args.architectures:
        cfg["architectures"] = args.architectures
    if args.methods:
        cfg["methods"] = args.methods

    results_dir = cfg.get("results_dir", "results")
    tables_dir = os.path.join(results_dir, "tables")
    raw_dir = os.path.join(results_dir, "raw")
    fig_dir = os.path.join(results_dir, "figures")
    for d in (tables_dir, raw_dir, fig_dir):
        os.makedirs(d, exist_ok=True)

    set_global_seed(cfg.get("global_seed", 0))
    env_path = _emit_environment(cfg)
    print(f"[env] wrote {env_path}")
    print(f"[run] config={args.config} datasets={cfg['datasets']} "
          f"archs={cfg['architectures']} methods={len(cfg['methods'])} "
          f"splits={cfg['n_splits']}")

    t0 = time.time()
    results = Exp.run_experiment(cfg, log=print)
    raw = results["raw"]

    # --- raw parquet (one row per run) ---
    raw_path = os.path.join(raw_dir, "runs.parquet")
    raw.to_parquet(raw_path, index=False)
    results["raw_pp"].to_parquet(os.path.join(raw_dir, "runs_preproc.parquet"),
                                 index=False)
    print(f"[raw] wrote {raw_path} ({len(raw)} rows)")

    # --- aggregates + derived ---
    perf, markers = Exp.aggregate_performance(raw)
    brit, kendall_ds = Exp.compute_brittleness(raw, results["raw_pp"])
    dis = Exp.compute_disagreement(raw)

    # --- LaTeX tables ---
    Latex.emit_all(results, perf, markers, brit, kendall_ds, dis, cfg, tables_dir)
    for fn in ("performance_fairness.tex", "brittleness.tex",
               "disagreement.tex", "feasibility_matrix.tex"):
        print(f"[table] wrote {os.path.join(tables_dir, fn)}")

    _maybe_figures(raw, cfg, fig_dir)

    total = time.time() - t0
    n_ok = int((raw["status"] == "ok").sum())
    n_struct = int((raw["status"] == "structural").sum())
    n_unavail = int((raw["status"] == "unavailable").sum())
    n_err = int((raw["status"] == "error").sum())
    print(f"\n[BUDGET] total runtime {total:.1f}s "
          f"({total/60:.1f} min). runs: ok={n_ok} "
          f"structural={n_struct} unavailable={n_unavail} error={n_err}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
