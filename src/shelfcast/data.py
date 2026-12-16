"""
Loading and validationg sales data.

Every data source is converted to one standard schema so the pipeline
(and the app) works with any retailer's data:

    date (datetime) | store (str) | item (str) | sales (float >= 0) | promo (float, optional)
""" 

from __future__ import annotations
from pathlib import Path
import pandas as pd

REQUIRED = ["date", "store", "item", "sales"]
SCHEMA = REQUIRED + ["promo"]

def standardize(df: pd.DataFrame, column_map: dict[str, str] | None = None) -> pd.DataFrame:
    """Rename columns to standard schema, fix types and fill gaps.

    column_map maps the source's column names to standard names,
    e.g. {"store_nbr": "store", "family": "item"}.
    """
    df = df.rename(columns=column_map or {})
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    if "promo" not in df.columns:
        df["promo"] = 0.0
    df = df[SCHEMA].copy()
    df["date"] = pd.to_datetime(df["date"])
    df["store"] = df["store"].astype(str)
    df["item"] = df["item"].astype(str)
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce").clip(lower=0)
    df["promo"] = pd.to_numeric(df["promo"], errors="coerce").fillna(0.0)

    # Combine duplicates rows (e.g. several transactions on the same day).
    df = df.groupby(["store", "item", "date"], as_index=False).agg(sales=("sales", "sum"), promo=("promo", "max"))
    return fill_missing_days(df)

def fill_missing_days(df: pd.DataFrame) -> pd.DataFrame:
    """Make every series a continuous daily sequence. Missing days count as zero sales."""
    full_dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    pieces = []
    for (store, item), g in df.groupby(["store", "item"], sort=False):
        g = g.set_index("date").reindex(full_dates)
        g.index.name = "date"
        g["store"], g["item"] = store, item
        g["sales"] = g["sales"].fillna(0.0)
        g["promo"] = g["promo"].fillna(0.0)
        pieces.append(g.reset_index())
    out = pd.concat(pieces, ignore_index=True)
    return out[SCHEMA].sort_values(["store", "item", "date"]).reset_index(drop=True)

def load_csv(path: str | Path, column_map: dict[str, str] | None = None) -> pd.DataFrame:
    return standardize(pd.read_csv(path), column_map)

def load_favorita(data_dir: str | Path = "data/raw", start: str | None = "2015-01-01") -> pd.DataFrame:
    """"Load Kaggle's 'Store Sales - Time Series Forecasting' (Favorita) train.csv."""
    df = pd.read_csv(Path(data_dir) / "train.csv", parse_dates=["date"])
    if start:
        df = df[df["date"] >= start]

    return standardize(df, {"store_nbr": "store", "family": "item", "onpromotion": "promo"})
