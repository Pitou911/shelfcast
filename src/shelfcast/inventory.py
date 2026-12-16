"""Turn forecasts into reorder recommendations: the part a shop owner actually pays for.

Uses the standard reorder-point policy:

    demand during lead time = sum of forecasts over the next `lead_time` days
    safety stock            = z(service level) * daily forecast error * sqrt(lead_time)
    reorder point           = demand during lead time + safety stock
    order quantity          = max(0, reorder point + demand during review period - stock on hand)
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

KEYS = ["store", "item"]


def z_score(service_level: float) -> float:
    if not 0.5 <= service_level < 1:
        raise ValueError("service_level must be between 0.5 and 1 (e.g. 0.95)")
    return NormalDist().inv_cdf(service_level)


def recommend_orders(
    forecast: pd.DataFrame,
    on_hand: pd.DataFrame | None = None,
    residual_std: pd.DataFrame | None = None,
    lead_time: int = 3,
    review_period: int = 7,
    service_level: float = 0.95,
) -> pd.DataFrame:
    """Compute one recommendation per store/item.

    forecast:     columns date, store, item, forecast (daily, starting tomorrow)
    on_hand:      columns store, item, on_hand (current stock); missing means 0
    residual_std: columns store, item, residual_std (daily forecast error from the backtest)
    """
    if lead_time + review_period > forecast["date"].nunique():
        raise ValueError("lead_time + review_period cannot exceed the forecast horizon")
    f = forecast.sort_values("date").copy()
    f["day"] = f.groupby(KEYS).cumcount()
    lt = f[f["day"] < lead_time].groupby(KEYS)["forecast"].sum().rename("lead_time_demand")
    rp = f[(f["day"] >= lead_time) & (f["day"] < lead_time + review_period)].groupby(KEYS)["forecast"].sum()
    out = pd.concat([lt, rp.rename("review_period_demand")], axis=1).reset_index()

    if residual_std is not None:
        out = out.merge(residual_std, on=KEYS, how="left")
    else:
        out["residual_std"] = np.nan
    # No error estimate: fall back to a Poisson-like error (std of about sqrt(daily mean))
    fallback = np.sqrt(out["lead_time_demand"] / lead_time)
    out["residual_std"] = out["residual_std"].fillna(fallback)

    out["safety_stock"] = z_score(service_level) * out["residual_std"] * np.sqrt(lead_time)
    out["reorder_point"] = out["lead_time_demand"] + out["safety_stock"]

    if on_hand is not None:
        oh = on_hand.assign(store=on_hand["store"].astype(str), item=on_hand["item"].astype(str))
        out = out.merge(oh[[*KEYS, "on_hand"]], on=KEYS, how="left")
    else:
        out["on_hand"] = np.nan
    out["on_hand"] = out["on_hand"].fillna(0.0)

    target = out["reorder_point"] + out["review_period_demand"]
    out["order_qty"] = np.ceil(np.maximum(0, target - out["on_hand"]))
    out["reorder_now"] = out["on_hand"] <= out["reorder_point"]
    daily = (out["lead_time_demand"] + out["review_period_demand"]) / (lead_time + review_period)
    out["days_of_cover"] = np.where(daily > 0, out["on_hand"] / daily.replace(0, np.nan), np.inf)
    return out.sort_values(["reorder_now", "order_qty"], ascending=[False, False]).reset_index(drop=True)