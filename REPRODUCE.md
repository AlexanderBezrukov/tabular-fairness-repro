# REPRODUCE.md — one-command reproduction

## Prerequisites

- The pinned environment (`requirements.txt`). On macOS, the GBDT libraries need
  the OpenMP runtime: `brew install libomp`.
- The harness sets `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1` itself
  (see `repro/__init__.py`) to avoid a PyTorch↔GBDT OpenMP deadlock and to aid
  determinism.

```bash
python -m pip install -r requirements.txt
```

### Optional dependencies used by the paper run

The paper's tables include FairGBM, AdaFair, and TabPFN cells. Reproducing
those cells (rather than getting honest `N/A (unavailable)` markers) needs:

- **FairGBM** — no macOS arm64 wheel; build from source (exact commands in the
  comment block of `requirements.txt`).
- **TabPFN** — the `tabpfn_client` cloud client (`pip install
  tabpfn-client==0.3.1`) plus an access token in the `TABPFN_TOKEN` env var
  (obtain via `tabpfn_client.get_access_token()`). TabPFN inference runs on
  the PriorLabs cloud and consumes account credits. Model-version provenance:
  the served model is chosen by the PriorLabs service, not pinned by the
  client (`TabPFNClassifier()` defaults to `model_path="auto"`); the paper
  run was served the **TabPFN v3** model (June 2026). The served version is
  not recorded inside the run artifacts themselves — the cache cells hold
  only status/metrics/runtime (see VERIFICATION.md M15). **You do not need
  any of this to reproduce the paper's TabPFN cells** — see the next
  subsection.

### Reproducing the TabPFN cells without a token

The paper run's 540 recorded TabPFN cells are shipped in
`results/reference/tabpfn_cache/`. Seed them into the run cache and the
harness reuses them instead of calling the cloud:

```bash
scripts/seed_tabpfn_cache.sh
make reproduce            # full paper tables, TabPFN column included, no cloud calls
```
- **AdaFair** — see below; it runs in its own virtualenv.

### AdaFair isolated environment

AdaFair 0.1.5 depends on pre-1.4 scikit-learn AdaBoost internals that the main
environment's scikit-learn (>= 1.6) has removed, so the harness runs the
genuine package in a dedicated venv via a subprocess bridge
(`repro/adafair_bridge.py`) rather than patching it. Create the venv at the
default lookup path:

```bash
python3 -m venv .venv_adafair
.venv_adafair/bin/pip install -r requirements-adafair.txt
```

A different location can be given via `ADAFAIR_PYTHON=/path/to/python` (env
var) or `adafair_python:` in the config. Without it, AdaFair cells are emitted
as an explicit error status rather than being silently skipped.

## One command

```bash
make reproduce          # runs config/smoke.yaml end-to-end
```

This:
1. writes `environment.txt` (resolved interpreter + `pip freeze`),
2. loads German + COMPAS + ACS-Employment (auto-download, cached),
3. runs the brittleness protocol (smoke: 5 splits) over XGBoost/LightGBM/MLP and
   the core method set,
4. writes `results/raw/runs.parquet` (one row per run) and
   `results/raw/runs_preproc.parquet`,
5. emits the four LaTeX tables into `results/tables/`,
6. writes optional boxplots to `results/figures/`,
7. prints a total runtime budget and a feasible/structural/unavailable tally.

Full protocol (25 splits, all datasets/methods/archs — long):

```bash
make reproduce-all       # python -m repro.run --config config/all.yaml
```

Subset overrides:

```bash
python -m repro.run --config config/all.yaml \
    --datasets german compas --architectures xgboost mlp \
    --methods unconstrained reweighing expgrad_dp threshold_eo
```

## Tests & reproducibility

```bash
make test                # metric unit tests (hand-computed) + structural feasibility
```

- Determinism: every cell is seeded from `(global_seed, split_seed, init_seed)`.
  Re-running with the same config reuses the per-cell cache under `.cache/`
  (resumable); deleting `.cache/` and re-running reproduces identical numbers
  given the seeds. `make clean-cache` drops the cache.

## Reference outputs of the paper run

`results/reference/` contains the exact artifacts of the run reported in the
paper (produced 2026-06-13 with `config/smoke.yaml`): the four `.tex` tables,
`runs.parquet` + `runs_preproc.parquet` (one row per evaluated cell), the three
`dp_diff_*.pdf` boxplots, and `environment.txt` — the resolved interpreter,
seeds, and `pip freeze` of that run. Fresh runs write to `results/tables/`,
`results/raw/`, and `results/figures/` (gitignored), so regenerated outputs can
be diffed against the reference without overwriting it.

## Table → paper-section mapping

| File | Table | Populates |
|---|---|---|
| `results/tables/performance_fairness.tex` | (dataset, arch, method) × {bal-acc, DP-diff, EO-diff, calib-ECE, DI-ratio, worst-subgrp}, each `median (IQR)` | §Empirical results — main performance/fairness table |
| `results/tables/brittleness.tex` | (dataset, method) × {dispersion(DP), dispersion(EO), rank-instability, preproc-sensitivity} | §Empirical results — brittleness / stability |
| `results/tables/disagreement.tex` | method × median signed Δ on {DP, EO, calib, DI, subgroup} vs unconstrained | §Empirical results — the "improve one axis, worsen another" finding (the displacement/laundering motivation) |
| `results/tables/feasibility_matrix.tex` | detector/method × {GBDT, Net, TabPFN} (✓ / ○ / N/A), `$\dagger$` = runtime-verified | §Method–architecture feasibility |

The survey section `\input{}`s these four files directly. They depend on the
`booktabs` and `tabularx` packages (and `\checkmark` from `amssymb`), plus a
centred `tabularx` column type in the preamble:

```latex
\newcolumntype{Y}{>{\centering\arraybackslash}X}
```

In the published paper, `feasibility_matrix.tex` and `disagreement.tex` are
`\input` in the reproducibility section and `performance_fairness.tex` +
`brittleness.tex` in the "Full reproducibility results" appendix. The paper's
copies carry light hand-applied layout edits (`\footnotesize`, inlined column
types; the feasibility matrix is hand-transposed to arch × method with
abbreviated headers) — the *content* is what the harness emits.

## What the harness cannot claim

See README "Key limitation": on real data the true bias is unknown, so a changed
fairness gap cannot be certified as *removed* vs *displaced/laundered*. The
disagreement table is the empirical surface of this; resolving it is left to the
survey's later, separate framework.
