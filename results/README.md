# results/ — paper artifact map

Fresh runs write to `results/tables/`, `results/raw/`, `results/figures/`
(gitignored). `results/reference/` holds the committed outputs of the exact
run reported in the paper (2026-06-13, `config/smoke.yaml`; provenance in
`reference/environment.txt`), plus `reference/tabpfn_cache/` — the paper
run's 540 recorded TabPFN cells (the only cells that need cloud access to
recompute; seed them with `scripts/seed_tabpfn_cache.sh` to reproduce the
full tables offline).

Two reference artifacts are the deterministic post-fix recomputation of
2026-07-16 rather than the June originals: `brittleness.tex` and
`runs_preproc.parquet` (see CHANGES §1.6 — the author-approved
oversample-seeding fix; only the preproc-sensitivity column / oversample
cells differ, everything else is bit-identical). The June originals are
preserved in `reference/pre_b1_fix/`.

## Artifact → command map

Every artifact below is produced by one command:

```bash
make reproduce            # = python -m repro.run --config config/smoke.yaml
```

| Paper artifact | File | Notes |
|---|---|---|
| Feasibility matrix (reproducibility section, `tab:feasibility_matrix`) | `results/tables/feasibility_matrix.tex` | Paper copy is hand-transposed (arch × method); content identical. |
| Disagreement table (reproducibility section, `tab:disagreement`) | `results/tables/disagreement.tex` | |
| Performance/fairness table (appendix, `tab:performance_fairness`) | `results/tables/performance_fairness.tex` | |
| Brittleness table (appendix, `tab:brittleness`) | `results/tables/brittleness.tex` | |
| DP-diff boxplots (appendix, `fig:repro-dp-splits`) | `results/figures/dp_diff_{compas,german,acs_employment}.pdf` | |
| Per-run raw results | `results/raw/runs.parquet` (primary preprocessing), `results/raw/runs_preproc.parquet` (all preprocessing configs) | One row per (dataset, arch, method, split, preproc): status, runtime, all 7 metrics. |

To re-emit the tables/parquets from an existing per-cell cache without any
model fitting or cloud calls:

```bash
python -m repro.run  --emit-env-only            # environment.txt only
python -m repro.finalize --config config/smoke.yaml
```

The full 25-split protocol (not used for the paper's reported tables):

```bash
make reproduce-all        # = python -m repro.run --config config/all.yaml
```

## Hardware & runtime of the reference run

- Apple M4 Pro (arm64), 24 GB RAM, macOS 26.3, Python 3.12.13,
  `OMP_NUM_THREADS=1`, `KMP_DUPLICATE_LIB_OK=TRUE`.
- Total compute across all 2160 cells: ≈ 4.9 h, of which ≈ 4.5 h is TabPFN
  cloud inference (network-bound). The three local architectures together take
  ≈ 21 min (XGBoost ≈ 2.5 min, LightGBM ≈ 8 min, MLP ≈ 11 min of cell time).
- The run is resumable: each (dataset, arch, method, split, preproc) cell is
  cached under `.cache/` on first computation, so interrupted runs continue
  where they stopped and repeat invocations reuse finished cells.
