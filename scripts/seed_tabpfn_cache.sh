#!/usr/bin/env bash
# Seed the run cache with the paper run's recorded TabPFN cells.
#
# The paper's TabPFN cells were computed locally on version-pinned open
# weights (tabpfn==8.1.0, checkpoint tabpfn-v3-classifier-v3_default.ckpt,
# H100). The weights are licence-gated (one-time PriorLabs licence
# acceptance) and inference is slow without a GPU, so the 900 recorded cells
# (5 datasets x 12 methods x 5 splits x 3 preprocessing configs) are shipped
# under results/reference/tabpfn_cache/. Copying them into .cache/ lets
# `make reproduce-paper` regenerate the FULL paper tables — TabPFN column
# included — with no licence, token, or GPU; all other cells are computed
# locally.
#
# Skip this script to instead recompute TabPFN yourself (licence + GPU
# recommended; see REPRODUCE.md) or to get honest "N/A (unavailable)" cells.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache/cells
cp results/reference/tabpfn_cache/cells/*.json .cache/cells/
echo "[seed_tabpfn_cache] seeded $(ls results/reference/tabpfn_cache/cells | wc -l | tr -d ' ') TabPFN cells into .cache/cells/"
