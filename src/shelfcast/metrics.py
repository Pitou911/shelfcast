"""Forecast accuracy metrics."""
from __future__ import annotations

import numpy as np

def rmsle(y, p) -> float:
    """Root mean squared log error (the Kaggle competition metric)."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2)))

def wape(y, p) -> float:
    """Weighted absolute percentage error: total absolute error / total sales.
    Easy to explain to a business: 'on average we are off by X% of volume'.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-9))

def bias(y, p) -> float:
    """Positive means we forecast too much on balance (overstock), negative means too little (stock-outs)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float((p - y).sum() / max(np.abs(y).sum(), 1e-9))

def all_metrics(y, p) -> dict[str, float]:
    return {"RMSLE": rmsle(y, p), "WAPE": wape(y, p), "Bias": bias(y, p)}