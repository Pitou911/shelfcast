"""Backtest, train and save the forecasting model.

    python scripts/train.py --data favorita      # real Kaggle data (run download_data.py first)
    python scripts/train.py --data sample        # synthetic demo data
    python scripts/train.py --data my_sales.csv  # your own CSV (date, store, item, sales[, promo])
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from shelfcast import Forecaster, load_csv, load_favorita, standardize
from shelfcast.holidays import load_favorita_calendar
from shelfcast.sample_data import make_sample_sales

ROOT = Path(__file__).resolve().parents[1]


def load(source: str, start: str) -> pd.DataFrame:
    if source == "favorita":
        return load_favorita(ROOT / "data" / "raw", start=start)
    if source == "sample":
        return standardize(make_sample_sales())
    return load_csv(source)


def plot_results(bt: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = bt["predictions"]

    # 1. Total daily sales: actual vs. forecast vs. baseline
    daily = pred.groupby("date")[["sales", "forecast", "naive_weekly"]].sum()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(daily.index, daily["sales"], "k-o", label="Actual", ms=4)
    ax.plot(daily.index, daily["forecast"], "-o", color="#2563eb", label="LightGBM", ms=4)
    ax.plot(daily.index, daily["naive_weekly"], "--", color="#9ca3af", label="Seasonal naive")
    ax.set_title("Holdout period: total daily sales across all stores and items")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_dir / "holdout_forecast.png", dpi=150)
    plt.close(fig)

    # 2. Feature importance
    imp = bt["importance"].head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index, imp.values, color="#2563eb")
    ax.set_title("Top 15 features (split count)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="favorita", help="'favorita', 'sample', or path to a CSV")
    p.add_argument("--horizon", type=int, default=14, help="days to forecast")
    p.add_argument("--start", default="2015-01-01", help="ignore Favorita data before this date")
    p.add_argument("--model-out", default=str(ROOT / "models" / "forecaster.joblib"))
    p.add_argument("--holidays", action=argparse.BooleanOptionalAction, default=True,
                   help="use Ecuador's holiday calendar (Favorita only); --no-holidays to compare")
    args = p.parse_args()

    t0 = time.time()
    df = load(args.data, args.start)
    print(f"Loaded {len(df):,} rows, {df.groupby(['store', 'item']).ngroups:,} series, "
          f"{df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}")

    calendar = None
    if args.data == "favorita" and args.holidays:
        calendar = load_favorita_calendar(ROOT / "data" / "raw")
        print(f"Using holiday calendar: {len(calendar):,} store-days with a holiday or event")
    model = Forecaster(horizon=args.horizon, calendar=calendar)
    bt = model.backtest(df)
    scores = pd.DataFrame(bt["scores"]).T
    print(f"\nBacktest on the last {args.horizon} days (after {bt['cutoff']:%Y-%m-%d}):")
    print(scores.round(4).to_string())

    reports = ROOT / "reports"
    plot_results(bt, reports / "figures")
    (reports / "metrics.json").write_text(json.dumps(
        {"data": args.data, "horizon": args.horizon, "cutoff": f"{bt['cutoff']:%Y-%m-%d}",
         "holidays": calendar is not None, "best_iteration": model.best_iteration,
         "scores": bt["scores"]}, indent=2))

    model.fit(df)
    model.save(args.model_out)
    print(f"\nSaved model to {args.model_out}, reports to {reports} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()