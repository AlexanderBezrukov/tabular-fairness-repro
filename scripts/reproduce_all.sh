#!/usr/bin/env bash
# One-shot reproduction of the paper configuration (config/paper.yaml).
# Wraps only the documented commands from README.md / REPRODUCE.md.
#
# Optional cells: FairGBM (source build) is NOT installed here; without it
# those cells are emitted as an explicit "N/A (unavailable)" rather than being
# silently skipped. TabPFN cells are seeded from the recorded reference cache
# (see REPRODUCE.md to recompute them on licence-gated local weights instead).
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"

echo "[reproduce_all] installing pinned requirements into: $($PYTHON -c 'import sys; print(sys.executable)')"
"$PYTHON" -m pip install -r requirements.txt

if [ ! -x .venv_adafair/bin/python ]; then
    echo "[reproduce_all] creating the isolated AdaFair venv (.venv_adafair)"
    "$PYTHON" -m venv .venv_adafair
    .venv_adafair/bin/pip install -r requirements-adafair.txt
fi

echo "[reproduce_all] unit tests (metrics + structural feasibility)"
make test PYTHON="$PYTHON"

echo "[reproduce_all] seeding recorded TabPFN cells (licence-gated weights not required)"
scripts/seed_tabpfn_cache.sh

echo "[reproduce_all] running the paper configuration (config/paper.yaml)"
make reproduce-paper PYTHON="$PYTHON"

echo "[reproduce_all] done."
echo "  tables : results/tables/     (compare with results/reference/)"
echo "  raw    : results/raw/"
echo "  figures: results/figures/"
