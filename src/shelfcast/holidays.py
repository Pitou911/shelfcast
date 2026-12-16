"""Holiday features for the Favorita data (Ecuador).

Holidays are published in advance, so, like promotions, it is safe to use them for the
day being forecast. That is not data leakage: on forecast day we already know them.

How Kaggle's holidays_events.csv works:
  type        Holiday / Transfer / Bridge / Additional = a day off or a special shopping day
              Event      = national events (Black Friday, Mother's Day, the 2016 earthquake...)
              Work Day   = a weekend day worked to make up for a Bridge day
  transferred True means the holiday was MOVED: on this date it is a normal day. The day it
              moved to has its own row with type "Transfer".
  locale      National (every store), Regional (stores in that state), Local (stores in that city)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FLAGS = ["hol_national", "hol_local", "hol_event", "hol_workday"]
DAY_OFF = {"Holiday", "Transfer", "Bridge", "Additional"}
MAX_DISTANCE = 14  # "days until / since a holiday" is capped: further away means no effect


def build_calendar(holidays: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """One row per (store, date) that has any holiday flag: store, date, hol_national, hol_local, ..."""
    h = holidays.copy()
    h["date"] = pd.to_datetime(h["date"])
    h = h[~h["transferred"].astype(bool)]  # moved away: a normal day on this date

    stores = stores.assign(store=stores["store_nbr"].astype(str))
    rows = []
    for _, r in h.iterrows():
        if r["locale"] == "National":
            who = stores["store"]
        elif r["locale"] == "Regional":
            who = stores.loc[stores["state"] == r["locale_name"], "store"]
        else:  # Local
            who = stores.loc[stores["city"] == r["locale_name"], "store"]

        flag = ("hol_event" if r["type"] == "Event" else
                "hol_workday" if r["type"] == "Work Day" else
                "hol_national" if r["locale"] == "National" else "hol_local")
        rows += [(s, r["date"], flag) for s in who]

    cal = pd.DataFrame(rows, columns=["store", "date", "flag"]).drop_duplicates()
    cal["value"] = 1
    cal = cal.pivot_table(index=["store", "date"], columns="flag", values="value", fill_value=0).reset_index()
    for f in FLAGS:  # make sure every flag column exists, even if the data had none of that type
        if f not in cal.columns:
            cal[f] = 0
    return cal[["store", "date", *FLAGS]]


def add_holiday_features(df: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Add holiday flags plus the distance to the nearest national holiday."""
    df = df.merge(calendar, on=["store", "date"], how="left")  # left merge keeps df's row order
    df[FLAGS] = df[FLAGS].fillna(0).astype(int)

    # People stock up before a holiday and shop less right after it
    national = np.sort(calendar.loc[calendar["hol_national"] == 1, "date"].unique()).astype("datetime64[D]")
    d = df["date"].to_numpy().astype("datetime64[D]")
    if len(national) == 0:
        df["days_to_holiday"] = df["days_since_holiday"] = MAX_DISTANCE
        return df
    nxt = np.searchsorted(national, d, side="left")           # first holiday on or after d
    prv = np.searchsorted(national, d, side="right") - 1      # last holiday on or before d
    to = (national[np.minimum(nxt, len(national) - 1)] - d).astype(int)
    since = (d - national[np.maximum(prv, 0)]).astype(int)
    df["days_to_holiday"] = np.where(nxt < len(national), np.minimum(to, MAX_DISTANCE), MAX_DISTANCE)
    df["days_since_holiday"] = np.where(prv >= 0, np.minimum(since, MAX_DISTANCE), MAX_DISTANCE)
    return df


def load_favorita_calendar(data_dir: str | Path = "data/raw") -> pd.DataFrame:
    data_dir = Path(data_dir)
    return build_calendar(pd.read_csv(data_dir / "holidays_events.csv"), pd.read_csv(data_dir / "stores.csv"))
