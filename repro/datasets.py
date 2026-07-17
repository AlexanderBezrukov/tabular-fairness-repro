"""Dataset loaders, one per EU AI Act Annex III domain.

Contract
--------
Every dataset module exposes ``load(cfg) -> (X, y, sensitive, meta)`` where

- ``X``         : ``pandas.DataFrame`` of features (raw dtypes; encoding happens
                  later in the preprocessing step). Protected attributes remain
                  available to the model as features; their binarised group
                  labels are ALSO exposed separately (below) for metrics /
                  mitigation. This mirrors standard practice on these benchmarks.
- ``y``         : ``pandas.Series`` binary target, positive class = 1.
- ``sensitive`` : ``dict[str, pandas.Series]`` of binarised group labels,
                  1 = privileged, 0 = unprivileged (see the protocol table).
- ``meta``      : :class:`DatasetMeta`.

"Privileged" denotes the reference group named in the protocol table, not a
normative claim. Auto-download datasets (german, compas, acs_*, student_dropout)
are validated first; manual datasets raise a clear, DATA.md-referencing error
until their raw files are placed under ``cfg['data_dir']``.
"""
from __future__ import annotations

import io
import os
import zipfile
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

_DOWNLOAD_CACHE = os.path.join("data", "downloads")


# --------------------------------------------------------------------------- #
@dataclass
class DatasetMeta:
    name: str
    domain: str                       # EU AI Act Annex III reference
    target_name: str
    primary_sensitive: str            # key into `sensitive`
    categorical_cols: list[str]
    numeric_cols: list[str]
    access: str                       # "auto" | "manual"
    source: str
    n_rows: int = 0
    notes: str = ""
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Download helper (cached)
# --------------------------------------------------------------------------- #
def _cached_download(url: str, fname: str) -> bytes:
    os.makedirs(_DOWNLOAD_CACHE, exist_ok=True)
    path = os.path.join(_DOWNLOAD_CACHE, fname)
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return fh.read()
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "repro-bench/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    with open(path, "wb") as fh:
        fh.write(data)
    return data


def _subsample(X, y, sensitive, cap, seed):
    """Stratified-on-target subsample to `cap` rows, deterministically."""
    n = len(X)
    if cap is None or n <= cap:
        return X, y, sensitive
    from sklearn.model_selection import train_test_split

    idx = np.arange(n)
    keep, _ = train_test_split(
        idx, train_size=cap, random_state=seed, stratify=y.to_numpy()
    )
    keep = np.sort(keep)
    X2 = X.iloc[keep].reset_index(drop=True)
    y2 = y.iloc[keep].reset_index(drop=True)
    sens2 = {k: v.iloc[keep].reset_index(drop=True) for k, v in sensitive.items()}
    return X2, y2, sens2


# --------------------------------------------------------------------------- #
# German Credit (Statlog) — Credit §5(b) — UCI auto
# --------------------------------------------------------------------------- #
_GERMAN_COLS = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment", "installment_rate", "personal_status_sex",
    "other_debtors", "residence_since", "property", "age", "other_installment",
    "housing", "existing_credits", "job", "num_dependents", "telephone",
    "foreign_worker", "target",
]
_GERMAN_CAT = [
    "checking_status", "credit_history", "purpose", "savings_status",
    "employment", "personal_status_sex", "other_debtors", "property",
    "other_installment", "housing", "job", "telephone", "foreign_worker",
]
_GERMAN_NUM = [
    "duration", "credit_amount", "installment_rate", "residence_since", "age",
    "existing_credits", "num_dependents",
]


def load_german(cfg) -> tuple:
    url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
           "statlog/german/german.data")
    raw = _cached_download(url, "german.data")
    df = pd.read_csv(io.BytesIO(raw), sep=r"\s+", header=None, names=_GERMAN_COLS)

    # Target: 1 = good credit -> 1 (positive) ; 2 = bad -> 0
    y = (df["target"] == 1).astype(int).rename("good_credit")

    # sex from personal_status_sex: male = A91,A93,A94 ; female = A92,A95
    male = df["personal_status_sex"].isin(["A91", "A93", "A94"])
    sex = male.astype(int).rename("sex")               # 1=male(priv)
    age_group = (df["age"] >= 25).astype(int).rename("age_group")  # 1=>=25 priv

    X = df.drop(columns=["target"]).reset_index(drop=True)
    sensitive = {"sex": sex.reset_index(drop=True),
                 "age": age_group.reset_index(drop=True)}
    meta = DatasetMeta(
        name="german", domain="Credit §5(b)", target_name="good_credit",
        primary_sensitive="sex", categorical_cols=list(_GERMAN_CAT),
        numeric_cols=list(_GERMAN_NUM), access="auto",
        source="UCI Statlog (German Credit Data)", n_rows=len(X),
        notes="sex: male(priv)/female ; age: >=25(priv)/<25",
    )
    return X, y, sensitive, meta


# --------------------------------------------------------------------------- #
# COMPAS (two-years) — Law §6 — ProPublica GitHub auto
# --------------------------------------------------------------------------- #
def load_compas(cfg) -> tuple:
    url = ("https://raw.githubusercontent.com/propublica/compas-analysis/"
           "master/compas-scores-two-years.csv")
    raw = _cached_download(url, "compas-scores-two-years.csv")
    df = pd.read_csv(io.BytesIO(raw))

    # Standard ProPublica filtering.
    df = df[
        (df["days_b_screening_arrest"] <= 30)
        & (df["days_b_screening_arrest"] >= -30)
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
        & (df["score_text"] != "N/A")
    ].copy()

    # Restrict to the two race groups named in the protocol table for a clean
    # binarisation (a common convention in COMPAS fairness studies).
    df = df[df["race"].isin(["Caucasian", "African-American"])].copy()

    feature_cols = [
        "sex", "age", "age_cat", "race", "juv_fel_count", "juv_misd_count",
        "juv_other_count", "priors_count", "c_charge_degree",
    ]
    X = df[feature_cols].reset_index(drop=True)
    y = df["two_year_recid"].astype(int).reset_index(drop=True).rename("two_year_recid")

    race = (df["race"] == "Caucasian").astype(int).rename("race")   # 1=Caucasian priv
    sex = (df["sex"] == "Male").astype(int).rename("sex")           # 1=Male priv
    sensitive = {"race": race.reset_index(drop=True),
                 "sex": sex.reset_index(drop=True)}

    meta = DatasetMeta(
        name="compas", domain="Law §6", target_name="two_year_recid",
        primary_sensitive="race",
        categorical_cols=["sex", "age_cat", "race", "c_charge_degree"],
        numeric_cols=["age", "juv_fel_count", "juv_misd_count",
                      "juv_other_count", "priors_count"],
        access="auto", source="ProPublica compas-analysis", n_rows=len(X),
        notes="race: Caucasian(priv)/African-American (filtered to these two)",
    )
    return X, y, sensitive, meta


# --------------------------------------------------------------------------- #
# folktables (ACS) — auto. Employment §4 and Public-coverage Health §5(a),(c).
# --------------------------------------------------------------------------- #
def _load_folktables(cfg, which: str) -> tuple:
    from folktables import ACSDataSource, ACSEmployment, ACSPublicCoverage

    state = cfg.get("acs_state", "CA")
    year = str(cfg.get("acs_year", 2018))
    root = os.path.join(_DOWNLOAD_CACHE, "folktables")
    os.makedirs(root, exist_ok=True)
    ds = ACSDataSource(survey_year=year, horizon="1-Year", survey="person",
                       root_dir=root)
    data = ds.get_data(states=[state], download=True)

    task = ACSEmployment if which == "employment" else ACSPublicCoverage
    feats, label, _group = task.df_to_pandas(data)
    X = feats.reset_index(drop=True)
    y = pd.Series(label.to_numpy().ravel().astype(int), name=which).reset_index(drop=True)

    # SEX: 1 Male(priv), 2 Female ; RAC1P: 1 White(priv), 2 Black.
    sex = (X["SEX"] == 1).astype(int).rename("sex")
    # Restrict race to White/Black for a clean binarisation, drop others.
    race_mask = X["RAC1P"].isin([1, 2])
    X = X[race_mask].reset_index(drop=True)
    y = y[race_mask].reset_index(drop=True)
    sex = sex[race_mask].reset_index(drop=True)
    race = (X["RAC1P"] == 1).astype(int).rename("race")
    sensitive = {"sex": sex, "race": race}

    cat = [c for c in X.columns if c in {
        "SCHL", "MAR", "RELP", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC",
        "NATIVITY", "DEAR", "DEYE", "DREM", "SEX", "RAC1P", "COW", "OCCP",
        "POBP", "FER", "ST", "DEROG"}]
    num = [c for c in X.columns if c not in cat]
    name = f"acs_{which}"
    domain = "Employment §4" if which == "employment" else "Health/benefits §5(a),(c)"
    meta = DatasetMeta(
        name=name, domain=domain, target_name=which, primary_sensitive="sex",
        categorical_cols=cat, numeric_cols=num, access="auto",
        source=f"folktables ACS {which} {state} {year} 1-Year", n_rows=len(X),
        notes="sex: Male(priv)/Female ; race RAC1P: White(priv)/Black (filtered)",
    )
    X, y, sensitive = _subsample(X, y, sensitive,
                                 cfg.get("subsample_cap"), cfg.get("global_seed", 0))
    meta.n_rows = len(X)
    return X, y, sensitive, meta


def load_acs_employment(cfg):
    return _load_folktables(cfg, "employment")


def load_acs_public_coverage(cfg):
    return _load_folktables(cfg, "public_coverage")


# --------------------------------------------------------------------------- #
# Student Dropout (2022) — Education §3 — UCI auto
# --------------------------------------------------------------------------- #
def load_student_dropout(cfg) -> tuple:
    url = ("https://archive.ics.uci.edu/static/public/697/"
           "predict+students+dropout+and+academic+success.zip")
    raw = _cached_download(url, "student_dropout.zip")
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        with zf.open(csv_name) as fh:
            df = pd.read_csv(fh, sep=";")

    df.columns = [c.strip() for c in df.columns]
    # Drop "Enrolled"; Dropout vs Graduate. positive = Dropout (1).
    df = df[df["Target"].isin(["Dropout", "Graduate"])].copy()
    y = (df["Target"] == "Dropout").astype(int).reset_index(drop=True).rename("dropout")
    # Gender: 1 = male, 0 = female (UCI codebook). privileged = male = 1.
    gender = df["Gender"].astype(int).reset_index(drop=True).rename("gender")
    X = df.drop(columns=["Target"]).reset_index(drop=True)
    sensitive = {"gender": gender}
    cat = [c for c in X.columns if X[c].nunique() <= 15 and c != "Gender"]
    num = [c for c in X.columns if c not in cat]
    meta = DatasetMeta(
        name="student_dropout", domain="Education §3", target_name="dropout",
        primary_sensitive="gender", categorical_cols=cat, numeric_cols=num,
        access="auto", source="UCI 697 (Predict students' dropout)", n_rows=len(X),
        notes="gender: male(priv)/female ; dropped 'Enrolled'",
    )
    return X, y, sensitive, meta


# --------------------------------------------------------------------------- #
# Manual datasets — clear placement instructions, no silent fabrication.
# --------------------------------------------------------------------------- #
def _manual_error(name: str, expected: str, cfg) -> Exception:
    path = os.path.join(cfg.get("data_dir", "data/manual"), expected)
    return FileNotFoundError(
        f"[{name}] is a MANUAL dataset. Expected raw data at: {path}\n"
        f"See DATA.md for exact download + placement steps. Auto-download "
        f"datasets (german, compas, acs_*) are available without setup."
    )


def load_hmda(cfg) -> tuple:
    data_dir = cfg.get("data_dir", "data/manual")
    path = os.path.join(data_dir, "hmda_lar.csv")
    if not os.path.exists(path):
        raise _manual_error("hmda", "hmda_lar.csv", cfg)
    df = pd.read_csv(path)
    # Expected pre-cleaned columns: action_taken, derived_race, derived_sex, ...
    df = df[df["action_taken"].isin([1, 3])].copy()      # originated / denied
    y = (df["action_taken"] == 1).astype(int).reset_index(drop=True).rename("approved")
    race_mask = df["derived_race"].isin(["White", "Black or African American"])
    df = df[race_mask].copy()
    y = y[race_mask.values].reset_index(drop=True)
    race = (df["derived_race"] == "White").astype(int).reset_index(drop=True).rename("race")
    sex = (df["derived_sex"] == "Male").astype(int).reset_index(drop=True).rename("sex")
    drop = [c for c in ["action_taken"] if c in df.columns]
    X = df.drop(columns=drop).reset_index(drop=True)
    sensitive = {"race": race, "sex": sex}
    cat = [c for c in X.columns if X[c].dtype == object]
    num = [c for c in X.columns if c not in cat]
    meta = DatasetMeta(
        name="hmda", domain="Credit §5(b)", target_name="approved",
        primary_sensitive="race", categorical_cols=cat, numeric_cols=num,
        access="manual", source="CFPB HMDA LAR", n_rows=len(X),
        notes="race: White(priv)/Black ; sex: Male(priv)/Female",
    )
    return _wrap_subsample(X, y, sensitive, meta, cfg)


def load_wcld(cfg) -> tuple:
    data_dir = cfg.get("data_dir", "data/manual")
    path = os.path.join(data_dir, "wcld.csv")
    if not os.path.exists(path):
        raise _manual_error("wcld", "wcld.csv", cfg)
    df = pd.read_csv(path)
    y = df["recidivism"].astype(int).reset_index(drop=True).rename("recidivism")
    race = (df["race"] == "White").astype(int).reset_index(drop=True).rename("race")
    sex = (df["sex"] == "Male").astype(int).reset_index(drop=True).rename("sex")
    X = df.drop(columns=["recidivism"]).reset_index(drop=True)
    sensitive = {"race": race, "sex": sex}
    cat = [c for c in X.columns if X[c].dtype == object]
    num = [c for c in X.columns if c not in cat]
    meta = DatasetMeta(
        name="wcld", domain="Law §6", target_name="recidivism",
        primary_sensitive="race", categorical_cols=cat, numeric_cols=num,
        access="manual", source="Wisconsin Circuit Court (WCLD)", n_rows=len(X),
        notes="race: White(priv)/Black ; sex: Male(priv)/Female",
    )
    return _wrap_subsample(X, y, sensitive, meta, cfg)


def load_meps19(cfg) -> tuple:
    # AIF360's MEPSDataset19 expects the raw AHRQ file placed under aif360's
    # data dir. We surface a clear error if it is not present.
    try:
        from aif360.datasets import MEPSDataset19
    except Exception as exc:  # pragma: no cover
        raise ImportError(f"aif360 MEPS loader unavailable: {exc}")
    try:
        ds = MEPSDataset19()
    except Exception as exc:
        raise _manual_error("meps19", "h181.csv (AIF360 data dir)", cfg) from exc
    df, _ = ds.convert_to_dataframe()
    label = ds.label_names[0]
    y = (df[label] == ds.favorable_label).astype(int).reset_index(drop=True).rename("high_util")
    # RACE is the protected attribute in aif360's MEPS (1 = White).
    race = df["RACE"].astype(int).reset_index(drop=True).rename("race")
    X = df.drop(columns=[label]).reset_index(drop=True)
    sensitive = {"race": race}
    meta = DatasetMeta(
        name="meps19", domain="Health/benefits §5(a),(c)", target_name="high_util",
        primary_sensitive="race", categorical_cols=[],
        numeric_cols=list(X.columns), access="manual",
        source="AIF360 MEPSDataset19 (AHRQ)", n_rows=len(X),
        notes="race: White(priv)/non-White",
    )
    return _wrap_subsample(X, y, sensitive, meta, cfg)


def load_oulad(cfg) -> tuple:
    data_dir = cfg.get("data_dir", "data/manual")
    path = os.path.join(data_dir, "oulad_studentInfo.csv")
    if not os.path.exists(path):
        raise _manual_error("oulad", "oulad_studentInfo.csv", cfg)
    df = pd.read_csv(path)
    # Fail/Withdrawn -> 1 (adverse) ; Pass/Distinction -> 0
    df = df[df["final_result"].isin(["Pass", "Fail", "Withdrawn", "Distinction"])].copy()
    y = df["final_result"].isin(["Fail", "Withdrawn"]).astype(int).reset_index(drop=True).rename("fail")
    gender = (df["gender"] == "M").astype(int).reset_index(drop=True).rename("gender")
    disability = (df["disability"] == "N").astype(int).reset_index(drop=True).rename("disability")
    X = df.drop(columns=["final_result"]).reset_index(drop=True)
    sensitive = {"gender": gender, "disability": disability}
    cat = [c for c in X.columns if X[c].dtype == object]
    num = [c for c in X.columns if c not in cat]
    meta = DatasetMeta(
        name="oulad", domain="Education §3", target_name="fail",
        primary_sensitive="gender", categorical_cols=cat, numeric_cols=num,
        access="manual", source="Open University Learning Analytics Dataset",
        n_rows=len(X),
        notes="gender: M(priv)/F ; disability: N(priv)/Y",
    )
    return _wrap_subsample(X, y, sensitive, meta, cfg)


def _wrap_subsample(X, y, sensitive, meta, cfg):
    X, y, sensitive = _subsample(X, y, sensitive,
                                 cfg.get("subsample_cap"), cfg.get("global_seed", 0))
    meta.n_rows = len(X)
    return X, y, sensitive, meta


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
REGISTRY: dict[str, Callable] = {
    "german": load_german,
    "compas": load_compas,
    "acs_employment": load_acs_employment,
    "acs_public_coverage": load_acs_public_coverage,
    "student_dropout": load_student_dropout,
    "hmda": load_hmda,
    "wcld": load_wcld,
    "meps19": load_meps19,
    "oulad": load_oulad,
}

AUTO_DATASETS = {"german", "compas", "acs_employment", "acs_public_coverage",
                 "student_dropout"}


def load(name: str, cfg: dict) -> tuple:
    if name not in REGISTRY:
        raise KeyError(f"Unknown dataset '{name}'. Known: {sorted(REGISTRY)}")
    X, y, sensitive, meta = REGISTRY[name](cfg)
    # Validate the contract.
    assert isinstance(X, pd.DataFrame) and isinstance(y, pd.Series)
    assert set(y.unique()) <= {0, 1}, f"{name}: target not binary {set(y.unique())}"
    for k, s in sensitive.items():
        assert set(pd.unique(s)) <= {0, 1}, f"{name}: sensitive {k} not binarised"
        assert len(s) == len(X), f"{name}: sensitive {k} length mismatch"
    assert meta.primary_sensitive in sensitive
    return X, y, sensitive, meta
