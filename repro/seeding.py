"""Centralised, deterministic seeding.

Every stochastic component routes through `set_global_seed` so that a given
(config, seed) pair is bit-reproducible. We seed Python's `random`, NumPy, and
(if installed) PyTorch, and we force PyTorch into deterministic algorithms.
"""
from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed all RNGs we rely on. Idempotent; safe to call per split/seed."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():  # pragma: no cover - no GPU in CI
            torch.cuda.manual_seed_all(seed)
        # Best-effort determinism. warn_only=True so we never hard-crash on a
        # kernel lacking a deterministic implementation.
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:  # pragma: no cover - torch optional at import time
        pass


def derive_seed(*parts: object) -> int:
    """Derive a stable 32-bit seed from arbitrary parts (e.g. dataset, split).

    Deterministic across processes: uses a fixed hash, not Python's salted
    `hash()`. Lets us give each (dataset, arch, method, split, init) cell its
    own reproducible RNG stream.
    """
    import hashlib

    key = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:4], "big")
