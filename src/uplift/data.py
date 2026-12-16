"""Hillstrom MineThatData e-mail experiment: download, load and build features.

64,000 customers who bought in the last 12 months were randomly split into
three arms (men's e-mail, women's e-mail, no e-mail). Outcomes are measured
over the two weeks after the send: visit, conversion and spend.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"

CONTROL = "No E-Mail"
ARMS = {"mens": "Mens E-Mail", "womens": "Womens E-Mail"}
OUTCOMES = ["visit", "conversion", "spend"]

NUMERIC = ["recency", "history", "mens", "womens", "newbie"]
# "Surburban" is the spelling used in the source file.
CATEGORICAL = {
    "zip_code": ["Surburban", "Urban", "Rural"],
    "channel": ["Web", "Phone", "Multichannel"],
}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def download(path: Path) -> Path:
    """Download the CSV if it is missing and check its checksum."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    digest = sha256(path)
    if digest != SHA256:
        raise ValueError(f"unexpected checksum for {path}: {digest}")
    return path


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate(df)
    return df


def validate(df: pd.DataFrame) -> None:
    """Fail loudly if the file is not what the analysis assumes."""
    required = set(NUMERIC) | set(CATEGORICAL) | set(OUTCOMES) | {"segment"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if df[sorted(required)].isna().any().any():
        raise ValueError("unexpected missing values")
    if not set(df["segment"]) <= {CONTROL, *ARMS.values()}:
        raise ValueError("unexpected segment values")
    for col, levels in CATEGORICAL.items():
        if not set(df[col]) <= set(levels):
            raise ValueError(f"unexpected levels in {col}")
    for col in ("visit", "conversion"):
        if not set(df[col]) <= {0, 1}:
            raise ValueError(f"{col} must be binary")


def make_features(df: pd.DataFrame, drop_first: bool = False) -> pd.DataFrame:
    """Pre-treatment covariates only. `history_segment` is a binned copy of
    `history`, so it is left out.

    drop_first=True drops one level per categorical (for linear regression
    with an intercept).
    """
    parts = [df[NUMERIC].astype(float)]
    for col, levels in CATEGORICAL.items():
        for level in levels[1:] if drop_first else levels:
            parts.append((df[col] == level).astype(float).rename(f"{col}_{level.lower()}"))
    return pd.concat(parts, axis=1)


def arm_vs_control(df: pd.DataFrame, arm: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Rows of one e-mail arm plus the control arm, and the 0/1 treatment flag."""
    sub = df[df["segment"].isin([ARMS[arm], CONTROL])].reset_index(drop=True)
    t = (sub["segment"] == ARMS[arm]).to_numpy().astype(int)
    return sub, t
