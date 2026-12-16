"""Create a Kaggle submission for "Store Sales - Time Series Forecasting" (public score 0.406).

    python scripts/make_submission.py

Trains one model per day ahead (1-16) on all of train.csv with holiday features, forecasts
the 16 days in test.csv, and writes submission.csv with the two columns Kaggle expects: id, sales.
Takes about 20-30 minutes. The same steps, with explanations, are in notebooks/shelfcast_kaggle.ipynb.
"""
import time
from pathlib import Path

import pandas as pd

from shelfcast import Forecaster, load_favorita
from shelfcast.holidays import load_favorita_calendar

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "submission.csv"
TREES = 733  # chosen by early stopping in a backtest; early stopping is noisy, so it is fixed here


def main() -> None:
    df = load_favorita(RAW)
    calendar = load_favorita_calendar(RAW)
    test = pd.read_csv(RAW / "test.csv", parse_dates=["date"])
    test["store"] = test["store_nbr"].astype(str)
    test["item"] = test["family"]
    horizon = test["date"].nunique()  # Kaggle asks for 16 days
    print(f"Forecasting {horizon} days: {test['date'].min():%Y-%m-%d} to {test['date'].max():%Y-%m-%d}")

    # Promotions in the test period are planned in advance, and test.csv gives them to us
    promo = test.rename(columns={"onpromotion": "promo"})[["date", "store", "item", "promo"]]

    # One model per day ahead: model h may use sales up to h days before the day it predicts,
    # so tomorrow's forecast sees yesterday's sales instead of sales from 16 days ago
    parts, start = [], time.time()
    for h in range(1, horizon + 1):
        model = Forecaster(horizon=h, calendar=calendar)
        model.best_iteration = TREES
        model.fit(df)
        fc = model.predict(df, future_promo=promo)
        parts.append(fc[fc["date"] == fc["date"].max()])  # keep only the day this model is for
        print(f"day {h} done ({time.time() - start:.0f}s)")
    fc = pd.concat(parts)

    sub = test.merge(fc[["date", "store", "item", "forecast"]], on=["date", "store", "item"], how="left")
    if sub["forecast"].isna().any():
        raise RuntimeError("Some test rows got no forecast")

    # A product a store hasn't sold for 8 weeks gets exactly 0. Some of them have promotions on
    # the first test day; the model reacts to those, but they almost certainly sell nothing.
    recent = df[df["date"] > df["date"].max() - pd.Timedelta(days=56)]
    dead = recent.groupby(["store", "item"])["sales"].sum().pipe(lambda s: s[s == 0]).reset_index()[["store", "item"]]
    dead["dead"] = True
    sub = sub.merge(dead, on=["store", "item"], how="left")
    sub.loc[sub["dead"].eq(True), "forecast"] = 0.0

    sub[["id"]].assign(sales=sub["forecast"]).to_csv(OUT, index=False)
    print(f"Wrote {len(sub):,} rows to {OUT}")


if __name__ == "__main__":
    main()
