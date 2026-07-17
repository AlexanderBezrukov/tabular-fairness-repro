# DATA.md — dataset acquisition & placement

Convention for every dataset: protected attributes are binarised to
`{1 = privileged, 0 = unprivileged}` per the protocol table; one **primary**
attribute per dataset is used for the headline metrics, others are reported too.

## Auto-download (no setup required)

These are fetched and cached under `data/downloads/` on first use:

| Dataset | Domain | Source (auto) |
|---|---|---|
| German Credit (Statlog) | Credit §5(b) | UCI `statlog/german/german.data` |
| COMPAS (two-years) | Law §6 | ProPublica `compas-scores-two-years.csv` (standard filtering; restricted to Caucasian / African-American) |
| ACS Employment | Employment §4 | folktables (CA, 2018, 1-Year; configurable via `acs_state`/`acs_year`) |
| ACS Public Coverage | Health/benefits §5(a),(c) | folktables (same source) |
| Student Dropout (2022) | Education §3 | UCI id 697 (zip; drops the "Enrolled" class) |

`folktables` downloads the Census person file for the requested state/year into
`data/downloads/folktables/`. Large states are subsampled to `subsample_cap`
(default 50k; 20k in smoke), stratified on the target.

## Manual datasets (place files, then they load)

Place files under `data/manual/` (configurable via `data_dir`). Each loader
raises a clear error naming the exact expected path until the file is present.
Respect each dataset's license/terms; we do not redistribute raw data.

### HMDA — Credit §5(b)
- Source: CFPB HMDA LAR (https://ffiec.cfpb.gov/data-publication/).
- Download one year for one or a few states; pre-clean to a CSV with at least
  `action_taken`, `derived_race`, `derived_sex` and your chosen features.
- Save as: `data/manual/hmda_lar.csv` (the loader filters to action_taken ∈
  {1 originated, 3 denied}; race ∈ {White, Black or African American}).
- Subsampled to ≤ `subsample_cap` (≤50k).

### WCLD — Law §6
- Source: Wisconsin Circuit Court / WCLD repository.
- Pre-clean to a CSV with `recidivism` (0/1), `race`, `sex`, plus features.
- Save as: `data/manual/wcld.csv`. Subsampled to ≤ `subsample_cap`.

### MEPS19 — Health/benefits §5(a),(c)
- Source: AHRQ MEPS Panel 19 (h181). AIF360 ships the loader `MEPSDataset19`
  but **not** the raw data (AHRQ terms).
- Run AIF360's data instructions, placing `h181.csv` in AIF360's data dir
  (`<aif360>/data/raw/meps/h181.csv`). The loader wraps `MEPSDataset19()`.
- Protected attribute: `RACE` (1 = White privileged / non-White).

### OULAD — Education §3
- Source: Open University Learning Analytics Dataset
  (https://analyse.kmi.open.ac.uk/open_dataset).
- Use `studentInfo.csv`; save as `data/manual/oulad_studentInfo.csv`.
- Target: Fail/Withdrawn → 1 vs Pass/Distinction → 0. Protected: `gender`
  (M privileged), `disability` (N privileged).

## Validation order

Validate auto-download datasets first (`config/smoke.yaml` uses German +
COMPAS + ACS Employment). Manual datasets are wired identically and activate as
soon as their files are placed.
