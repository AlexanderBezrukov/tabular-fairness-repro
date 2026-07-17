"""Reproducibility harness for an empirical fairness benchmark.

This package consolidates and REPRODUCES existing bias-detection and mitigation
methods on existing, regulation-mapped tabular datasets. It introduces no new
method, loss, or architecture. See README.md for scope and limitations.
"""

import os as _os

# Set BEFORE any OpenMP-backed library (torch / xgboost / lightgbm) is imported.
# torch and the GBDT libs each ship their own libomp; loading both in one process
# deadlocks on macOS. Allowing the duplicate runtime and pinning OMP to a single
# thread avoids the deadlock and also makes runs more deterministic.
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "0.1.0"
