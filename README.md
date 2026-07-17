# Fairness Reproducibility Benchmark Harness

[![DOI](https://zenodo.org/badge/1303369006.svg)](https://doi.org/10.5281/zenodo.21402914)

A **config-driven, reproducible** benchmark that consolidates and **reproduces
existing** bias-detection and mitigation methods on existing, regulation-mapped
tabular datasets, across three model families, under a repeated-resampling
**brittleness protocol**. It emits LaTeX tables that populate a survey's
empirical section.

> This is a **reproducibility study**. It introduces **no new** method, loss, or
> architecture — only library implementations of published methods. It does not
> tune methods to win, and makes no "best method" claims.

## Key limitation (stated up front)

On **real** data the *true* bias is unknown. This harness can show that a
fairness gap **changed** (shrank, grew, moved across subgroups), but it **cannot
certify that bias was removed** rather than merely **displaced or laundered**
into a different subgroup, axis, or the calibration error. We do **not** attempt
to resolve this here — it is precisely the motivation handed to the survey's
later, separate framework. Read every table with that caveat: the disagreement
table (one axis improves while another worsens) is the empirical face of it.

## What it does

- **Datasets** — one+ per EU AI Act Annex III domain (credit, law, employment,
  health/benefits, education). Auto-download: German Credit, COMPAS, ACS
  Employment / Public Coverage (folktables), Student Dropout. Manual (see
  [DATA.md](DATA.md)): HMDA, WCLD, MEPS19, OULAD.
- **Architectures** — GBDT (XGBoost primary, LightGBM), Net (sklearn MLP;
  FT-Transformer optional), TabPFN (optional, size-gated).
- **Detection** — TreeSHAP (GBDT), Integrated Gradients (Net). Structural
  feasibility is asserted programmatically (TreeSHAP attaches to trees and fails
  on nets; IG vice-versa) and feeds the feasibility matrix. LRP / InsideBias /
  IFBiD / TCAV / concept-erasure are declared "research-prototype, out of core"
  or "N/A (structural)" and are **not** attempted.
- **Mitigation** — pre (Reweighing, DisparateImpactRemover; AIF360), in
  (fairlearn ExponentiatedGradient with DemographicParity & EqualizedOdds;
  FairGBM and AdaFair for GBDT; a small PyTorch adversarial debiaser for Net),
  post (fairlearn ThresholdOptimizer, AIF360 CalibratedEqOdds). Baselines:
  unconstrained, and a **data-centric** baseline (data craft + reweighing, no
  in-processing) to test "data craft vs complex methods".
- **Metrics** — balanced accuracy, ROC-AUC, demographic-parity difference,
  equalized-odds difference, disparate-impact ratio (four-fifths), within-group
  ECE (max over groups), worst-case intersectional gap. Every metric is
  unit-tested against hand-computed toy inputs.
- **Brittleness** — repeated stratified shuffle-splits with fixed seeds
  (`0..n_splits-1`, identical across methods for paired comparison), stochastic
  models averaged over 3 init seeds. The full protocol (`config/all.yaml`) uses
  25 splits; the paper's reported run (`config/smoke.yaml`) uses 5 — see
  "The paper's configuration" below. Reports **distributions** (median, IQR),
  dispersion, rank-instability, and preprocessing-sensitivity. Never single
  points.

## Quick start

```bash
make reproduce            # SMOKE config end-to-end -> 4 .tex tables (fast)
make test                 # metric + feasibility unit tests
make reproduce-all        # FULL protocol (long)
```

Single entrypoint:

```bash
python -m repro.run --config config/smoke.yaml
python -m repro.run --config config/all.yaml --datasets german compas
```

See [REPRODUCE.md](REPRODUCE.md) for one-command reproduction and the mapping
from table files to the paper section.

## The paper's configuration

The tables and figures reported in the paper were produced with
**`config/smoke.yaml`**: German Credit + COMPAS + ACS Employment, four models
(XGBoost, LightGBM, MLP, TabPFN), all twelve methods, 5 stratified splits ×
3 preprocessing configs, init seeds {0, 1, 2}. The exact outputs of that run
(four `.tex` tables, per-run parquets, three boxplot figures) and its resolved
environment are committed under [results/reference/](results/README.md).
`config/all.yaml` is the full 25-split, nine-dataset protocol the harness
additionally wires; it was **not** used for the paper's reported tables.

`python -m repro.finalize --config config/smoke.yaml` regenerates the raw
parquets and all four tables **from the per-cell cache only** (no model
fitting, no cloud calls) — useful to re-emit tables after an interrupted run.
Cells absent from the cache are rendered honestly as `N/A (pending)`.

TabPFN is the one architecture whose cells cannot be recomputed locally (it
is served by the PriorLabs cloud; the paper run was served the TabPFN **v3**
model, June 2026). The paper run's 540 recorded TabPFN
cells are therefore shipped in `results/reference/tabpfn_cache/`; run
`scripts/seed_tabpfn_cache.sh` once and `make reproduce` regenerates the
full paper tables — TabPFN column included — with **no token and no cloud
calls**, while every other cell is recomputed locally.

## Feasibility, honestly

Architecture-infeasible cells are emitted as **`N/A (structural)`** — never
silently skipped or faked. A method that is feasible in principle but whose
optional dependency is not installed is emitted as **`N/A (unavailable)`** and
logged (distinct from structural). The feasibility matrix is regenerated from a
declared spec plus the runtime structural assertions.

## Reproducibility

Every run is seeded and resumable (per-cell cache under `.cache/`). All configs,
seeds, and the resolved environment (`environment.txt`, plus pinned
`requirements.txt`) are logged. `OMP_NUM_THREADS=1` is set to avoid an OpenMP
runtime deadlock between PyTorch and the GBDT libraries and to aid determinism.

## Citations & licenses

- Datasets: UCI (German Credit, Student Dropout), ProPublica (COMPAS), US Census
  via folktables (ACS), CFPB (HMDA), Wisconsin Circuit Court (WCLD), AHRQ via
  AIF360 (MEPS19), Open University (OULAD). Cite the original sources; respect
  each dataset's terms (see [DATA.md](DATA.md)).
- Methods: AIF360 (Bellamy et al. 2018), fairlearn (Bird et al. 2020), SHAP
  (Lundberg & Lee 2017), Captum (Kokhlikyan et al. 2020), FairGBM (Cruz et al.
  2023), AdaFair (Iosifidis & Ntoutsi 2019), folktables (Ding et al. 2021).

Code license: MIT (see [LICENSE](LICENSE)).

## Citing

If you use this harness, please cite the survey it accompanies (see
[CITATION.cff](CITATION.cff)):

> Oleksandr Bezrukov and Patrizio Pelliccione. *Fairness in High-Risk Tabular
> Decisions: A Survey of Datasets, Bias Detection, and Mitigation under the
> EU AI Act.*
