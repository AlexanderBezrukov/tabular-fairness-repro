# Fairness reproducibility harness — Makefile
#
# Override the interpreter on the command line if needed:
#   make reproduce PYTHON=/path/to/python
PYTHON ?= python3

CONFIG ?= config/smoke.yaml

# Avoid the PyTorch<->GBDT OpenMP deadlock (also set in repro/__init__.py) and
# keep runs deterministic. Exported here too so it is set before any dylib load.
export KMP_DUPLICATE_LIB_OK = TRUE
export OMP_NUM_THREADS = 1

.PHONY: help reproduce reproduce-paper reproduce-all smoke test lock env clean clean-cache

help:
	@echo "Targets:"
	@echo "  make reproduce       # fast 3-domain SMOKE config, emit all 4 .tex tables"
	@echo "  make reproduce-paper # the five-domain PAPER config (config/paper.yaml)"
	@echo "  make reproduce-all   # run the FULL config (config/all.yaml) — long"
	@echo "  make test            # run unit tests (metrics + feasibility)"
	@echo "  make lock            # write a pip freeze lockfile (requirements.lock.txt)"
	@echo "  make env             # write environment.txt for the current interpreter"
	@echo "  make clean-cache     # drop the fitted-model / results cache"
	@echo "  make clean           # remove generated results/ and cache"

# Acceptance target: smoke run, end-to-end, emits the four LaTeX tables.
reproduce:
	$(PYTHON) -m repro.run --config $(CONFIG)

# The five-domain configuration reported in the paper.
reproduce-paper:
	$(PYTHON) -m repro.run --config config/paper.yaml

reproduce-all:
	$(PYTHON) -m repro.run --config config/all.yaml

smoke: reproduce

test:
	$(PYTHON) -m pytest tests/ -q

lock:
	$(PYTHON) -m pip freeze > requirements.lock.txt
	@echo "Wrote requirements.lock.txt"

env:
	$(PYTHON) -m repro.run --emit-env-only

clean-cache:
	rm -rf .cache/*

clean: clean-cache
	rm -rf results/tables/*.tex results/raw/*.parquet results/figures/*.pdf
