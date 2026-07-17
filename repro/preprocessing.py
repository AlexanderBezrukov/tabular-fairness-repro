"""Preprocessing configurations (categorical encoding x imbalance handling).

Three documented configs drive the ``preprocessing_sensitivity`` brittleness
axis. A preprocessing config maps a raw feature ``DataFrame`` to a dense numeric
matrix (fit on train, applied to test) and supplies a base per-sample weight /
resampling strategy for imbalance handling.

Encoding:  ``onehot`` | ``ordinal``  (numeric cols always imputed + standardised)
Imbalance: ``none`` | ``class_weight`` (balanced sample weights)
                    | ``oversample``  (balanced, realised via integer resampling)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder, OrdinalEncoder, StandardScaler,
)


@dataclass
class PreprocConfig:
    name: str
    encoding: str       # "onehot" | "ordinal"
    imbalance: str      # "none" | "class_weight" | "oversample"


def build_transformer(cat_cols, num_cols, encoding: str) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    if encoding == "onehot":
        cat_enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    elif encoding == "ordinal":
        cat_enc = OrdinalEncoder(handle_unknown="use_encoded_value",
                                 unknown_value=-1)
    else:
        raise ValueError(f"unknown encoding {encoding!r}")
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("enc", cat_enc),
    ])
    return ColumnTransformer(
        [("num", num_pipe, list(num_cols)),
         ("cat", cat_pipe, list(cat_cols))],
        remainder="drop",
        sparse_threshold=0.0,
    )


def imbalance_weights(y: np.ndarray, mode: str) -> np.ndarray:
    """Base per-sample weights from the imbalance mode (before any mitigation)."""
    y = np.asarray(y)
    if mode == "none":
        return np.ones(len(y), dtype=float)
    # balanced: weight_i = N / (n_classes * count[class_i])
    classes, counts = np.unique(y, return_counts=True)
    n = len(y)
    cw = {c: n / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
    return np.array([cw[v] for v in y], dtype=float)


def force_resample(mode: str) -> bool:
    """Whether the imbalance mode must be realised by integer resampling."""
    return mode == "oversample"
