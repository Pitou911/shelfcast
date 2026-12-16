"""Feature engineering for direct multi-horizon forecasting.

We forcast the next `horizon` days from a cut-off date. To avoid leaking the future,
every sales-based feature for day t only uses sales up to day t - horizon. 
THat way a single model can predict every day in the horizon in one pass,
without feeding predictions back in recursively.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .holidays import add_holiday_features

KEYS = ["store", "item"]

def _weekly_lags(horizon: int, n: int = 4) -> list[int]:
    """Lags that fall on the same weekday as the target, all >= horizon."""
    first = int(np.ceil(horizon / 7) * 7)
    return [first + 7 * i for i in range(n)]

def add_features(df: pd.DataFrame, horizon: int, calendar: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add model features. df must be sorted by store, item, date and contain continuous days.

    calendar: optional holiday flags per store and date (see holidays.py).
    """
    df = df.sort_values(KEYS + ["date"]).reset_index(drop=True)
    sales = df.groupby(KEYS, sort=False)["sales"]
    shifted = sales.shift(horizon)
    grp = shifted.groupby([df["store"], df["item"]], sort=False)

    # Recent level and volatility, as of `horizon` days ago
    for w in (7, 14, 28, 56, 112):
        df[f"roll_mean_{w}"] = grp.transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
    df["roll_std_28"] = grp.transform(lambda s: s.rolling(28, min_periods=2).std())
    df["ewm_14"] = grp.transform(lambda s: s.ewm(span=14, ignore_na=True).mean())
    df["zero_share_28"] = grp.transform(lambda s: (s == 0).rolling(28, min_periods=1).mean())

    # Same-weekday history (weekly seasonality)
    wl = _weekly_lags(horizon)
    for lag in wl:
        df[f"lag_{lag}"] = sales.shift(lag)
    df["weekday_mean_4"] = df[[f"lag_{lag}" for lag in wl]].mean(axis=1)
    df["lag_364"] = sales.shift(364) # same weekday last year

    # Trend: short-term level relative to long-term level
    df["trend_7_56"] = df["roll_mean_7"] / (df["roll_mean_56"] + 1e-3)

    # Calendar
    d = df["date"].dt
    df["dayofweek"] = d.day_of_week
    df["day"] = d.day
    df["month"] = d.month
    df["weekofyear"] = d.isocalendar().week.astype(int).values
    df["is_month_end"] = d.is_month_end.astype(int)
    df["days_to_month_end"] = d.days_in_month - d.day

    # Promotions are planned ahead, so the promo for the target day is a known future input
    df["promo_log"] = np.log1p(df["promo"])

    # Holidays are also known ahead, so they describe the target day itself
    if calendar is not None:
        df = add_holiday_features(df, calendar)
    return df

def feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"date", "sales", "promo"}
    return [c for c in df.columns if c not in exclude]

def to_model_matrix(df: pd.DataFrame, cols: list[str], categories: dict[str, list[str]]) -> pd.DataFrame:
    """Select features and encode store/item as categorizals with a fixed category list."""
    X = df[cols].copy()
    for c in KEYS:
        X[c] = pd.Categorical(X[c], categories=categories[c])
    return X