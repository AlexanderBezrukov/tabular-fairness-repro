# results/ — paper artifact map

Fresh runs write to `results/tables/`, `results/raw/`, `results/figures/`
(gitignored). `results/reference/` holds the committed outputs of the exact
five-domain run reported in the paper (July 2026, `config/paper.yaml`):
tables, parquets, five figures, both resolved environments
(`environment.txt` for the local CPU cells, `environment-tabpfn-h100.txt`
for the TabPFN GPU cells), and `tabpfn_cache/` — the 900 recorded TabPFN
cells (seed with `scripts/seed_tabpfn_cache.sh` to reproduce the full tables
without the licence-gated weights or a GPU).

`results/reference/archive/` preserves earlier generations for provenance:
`june2026_cloud_3domain/` (the original three-domain run whose TabPFN cells
were served by the PriorLabs cloud — its 540 cloud cells support the paper's
cloud-vs-local drift figure) and `b1fix_3domain/` (the intermediate
three-domain artifacts regenerated after the author-approved
oversample-seeding fix, CHANGES §1.6).

## Artifact → command map

Every artifact below is produced by one command:

```bash
make reproduce-paper      # = python -m repro.run --config config/paper.yaml
```

| Paper artifact | File | Notes |
|---|---|---|
| Feasibility matrix (reproducibility section, `tab:feasibility_matrix`) | `results/tables/feasibility_matrix.tex` | Paper copy is hand-transposed (arch × method); content identical. |
| Disagreement table (reproducibility section, `tab:disagreement`) | `results/tables/disagreement.tex` | |
| Performance/fairness table (appendix, `tab:performance_fairness`) | `results/tables/performance_fairness.tex` | |
| Brittleness table (appendix, `tab:brittleness`) | `results/tables/brittleness.tex` | |
| DP-diff boxplots (appendix, `fig:repro-dp-splits`) | `results/figures/dp_diff_{compas,german,acs_employment,acs_public_coverage,student_dropout}.pdf` | |
| Per-run raw results | `results/raw/runs.parquet` (primary preprocessing), `results/raw/runs_preproc.parquet` (all preprocessing configs) | One row per (dataset, arch, method, split, preproc): status, runtime, all 7 metrics. |

To re-emit the tables/parquets from an existing per-cell cache without any
model fitting:

```bash
python -m repro.run  --emit-env-only            # environment.txt only
python -m repro.finalize --config config/paper.yaml
```

The full 25-split protocol (not used for the paper's reported tables):

```bash
make reproduce-all        # = python -m repro.run --config config/all.yaml
```

## Hardware & runtime of the reference run

The reference run is a composite of two legs, each with its environment
recorded in `results/reference/`:

- **Local architectures** (XGBoost, LightGBM, MLP; 2,700 cells): Apple M4 Pro
  (arm64), 24 GB RAM, macOS 26.3, Python 3.12.13, `OMP_NUM_THREADS=1`,
  `KMP_DUPLICATE_LIB_OK=TRUE`; ≈ 22 min per three-dataset batch (≈ 45 min for
  all five domains). Verified bit-reproducible across independent runs.
- **TabPFN** (900 cells): NVIDIA H100 80GB node (Linux, Python 3.11.6,
  `tabpfn==8.1.0`, `torch==2.10.0+cu128`), pinned checkpoint
  `tabpfn-v3-classifier-v3_default.ckpt`; ≈ 5.2 h wall (ExpGrad cells
  dominate — each fits TabPFN ~5×).
- The run is resumable: each (dataset, arch, method, split, preproc) cell is
  cached under `.cache/` on first computation, so interrupted runs continue
  where they stopped and repeat invocations reuse finished cells. Note that
  error cells are cached too — after fixing an environment problem (e.g. a
  missing AdaFair venv), run `make clean-cache` or delete the affected cells
  before re-running (see VERIFICATION.md M18).
