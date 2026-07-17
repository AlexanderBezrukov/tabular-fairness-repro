# data/

No raw data is redistributed in this repository (dataset licenses/terms
remain with their sources). See [../DATA.md](../DATA.md) — kept at the repo
root because the loaders' error messages reference it by that path — for:

- the five **auto-download** datasets (German Credit, COMPAS, ACS Employment,
  ACS Public Coverage, Student Dropout), fetched into `data/downloads/` on
  first use and cached;
- the four **manual** datasets (HMDA, WCLD, MEPS19, OULAD): exact download
  sources, pre-cleaning expectations, and the file names to place under
  `data/manual/`.

Both subdirectories are gitignored; `data/manual/.gitkeep` preserves the
placement directory.
