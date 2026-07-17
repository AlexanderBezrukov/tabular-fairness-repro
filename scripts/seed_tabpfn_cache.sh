#!/usr/bin/env bash
# Seed the run cache with the paper run's recorded TabPFN cells.
#
# TabPFN inference runs on the PriorLabs cloud (needs a TABPFN_TOKEN and
# consumes account credits), so unlike every other cell it cannot be
# recomputed locally. The paper run's 540 TabPFN cells
# (3 datasets x 12 methods x 5 splits x 3 preprocessing configs) are shipped
# under results/reference/tabpfn_cache/. Copying them into .cache/ lets
# `make reproduce` regenerate the FULL paper tables — TabPFN column included —
# with zero cloud calls; all other cells are still computed locally.
#
# Skip this script to instead recompute TabPFN yourself (token required) or
# to get honest "N/A (unavailable)" TabPFN cells.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache/cells
cp results/reference/tabpfn_cache/cells/*.json .cache/cells/
echo "[seed_tabpfn_cache] seeded $(ls results/reference/tabpfn_cache/cells | wc -l | tr -d ' ') TabPFN cells into .cache/cells/"
