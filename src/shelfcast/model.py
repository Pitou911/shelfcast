"""Training, backtesting and forecasting with a global LightGBM model."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import KEYS, add_features, feature_columns, to_model_matrix
from .metrics import all_metrics

DEFAULT_PARAMS = dict(
    objective="regression", # on log1p(sales), so it optimises RMSLE
    learning_rate = 0.05,
    num_leaves = 63,
    min_child_samples = 50,
    feature_fraction = 0.8,
    bagging_fraction = 0.8,
    bagging_freq = 1,
    lambda_l2 = 1.0,
    n_estimators = 2000,
    verbose = -1,
)

@dataclass
class Forecaster:
    horizon: int = 14
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    model: lgb.LGBMRegressor | None = None
    feature_cols: list[str] = field(default_factory=list)
    categories: dict[str, list[str]] = field(default_factory=dict)
    residual_std: pd.DataFrame | None = None # per-series daily error, used for safety stock
    best_iteration: int | None = None
    calendar: pd.DataFrame | None = None  # holiday flags per store and date (optional, see holidays.py)

    # ------------- training -------------
    def _matrix(self, feats: pd.DataFrame) -> pd.DataFrame:
        return to_model_matrix(feats, self.feature_cols, self.categories)

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        feats = add_features(df, self.horizon, self.calendar)
        self.feature_cols = feature_columns(feats)
        self.categories = {c: sorted(df[c].unique()) for c in KEYS}
        return feats

    def backtest(self, df: pd.DataFrame) -> dict:
        """Hold out the last `horizon` days, train on the rest, and score against baselines."""
        feats = self._prepare(df)
        cutoff = df["date"].max() - pd.Timedelta(days=self.horizon)
        # Skip each series' first weeks, where the history features are still empty
        start = df["date"].min() + pd.Timedelta(days=self.horizon + 28)
        train = feats[(feats["date"] > start) & (feats["date"] <= cutoff)]
        valid = feats[feats["date"] > cutoff]

        # Early stopping on the last part of the training window, so the holdout stays untouched
        es_cut = cutoff - pd.Timedelta(days=self.horizon)
        fit, es = train[train["date"] <= es_cut], train[train["date"] > es_cut]
        model = lgb.LGBMRegressor(**self.params)
        model.fit(
            self._matrix(fit), np.log1p(fit["sales"]),
            eval_X=self._matrix(es), eval_y=np.log1p(es["sales"]),
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        self.best_iteration = model.best_iteration_ or self.params["n_estimators"]

        pred = np.clip(np.expm1(model.predict(self._matrix(valid))), 0, None)
        result = valid[["date", *KEYS, "sales"]].copy()
        result["forecast"] = pred
        result = result.merge(baselines(df, cutoff, self.horizon), on=["date", *KEYS], how="left")

        err = (result["sales"] - result["forecast"]).groupby([result["store"], result["item"]])
        self.residual_std = err.std().fillna(0).rename("residual_std").reset_index()

        scores = {name: all_metrics(result["sales"], result[col]) for name, col in
                  [("LightGBM", "forecast"), ("Seasonal naive", "naive_weekly"), ("28-day average", "avg_28")]}
        importance = pd.Series(model.feature_importances_, index=self.feature_cols).sort_values(ascending=False)
        return {"scores": scores, "predictions": result, "importance": importance, "cutoff": cutoff}

    def fit(self, df:pd.DataFrame) -> "Forecaster":
        """Retrain on all data with the number of trees found in the backtest"""
        if self.best_iteration is None:
            self.backtest(df)
        feats = self._prepare(df)
        start = df["date"].min() + pd.Timedelta(days=self.horizon + 28)
        train = feats[feats["date"] > start]
        params = {**self.params, "n_estimators": self.best_iteration}
        self.model = lgb.LGBMRegressor(**params).fit(self._matrix(train), np.log1p(train["sales"]))
        return self
    
    # ------------- forecasting ---------------
    def predict(self, df: pd.DataFrame, future_promo: pd.DataFrame | None = None) -> pd.DataFrame:
        """Forecast the `horizon` days after the last date in df.
        
        future_promo: optional rows (date, store, item, promo) for planned promotions.
        """
        if self.model is None:
            raise RuntimeError("Call fit() first")
        last = df["date"].max()
        future_dates = pd.date_range(last + pd.Timedelta(days=1), periods=self.horizon, freq="D")
        series = df[KEYS].drop_duplicates()
        future = series.merge(pd.DataFrame({"date": future_dates}), how="cross")
        future["sales"], future["promo"] = np.nan, 0.0
        if future_promo is not None:
            fp = future_promo.assign(date=pd.to_datetime(future_promo["date"]), store=future_promo["store"].astype(str), item=future_promo["item"].astype(str))
            future = future.drop(columns="promo").merge(fp[["date", *KEYS, "promo"]], on=["date", *KEYS], how="left")
            future["promo"] = future["promo"].fillna(0.0)

        # Only the last ~400 days are needed to build the features
        recent = df[df["date"] > last - pd.Timedelta(days=400)]
        feats = add_features(pd.concat([recent, future], ignore_index=True), self.horizon, self.calendar)
        feats = feats[feats["date"] > last]
        out = feats[["date", *KEYS, "promo"]].copy()
        out["forecast"] = np.clip(np.expm1(self.model.predict(self._matrix(feats))), 0, None)
        return out.reset_index(drop=True)

    # ------------- persistence -----------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "Forecaster":
        return joblib.load(path)

def baselines(df: pd.DataFrame, cutoff: pd.Timestamp, horizon: int) -> pd.DataFrame:
    """Simple forecasts a shop owner might use, made at the cut-off with all data up to it."""
    hist = df[df["date"] <= cutoff]
    last_week = hist[hist["date"] > cutoff - pd.Timedelta(days=7)].copy()
    last_week["dow"] = last_week["date"].dt.day_of_week
    avg_28 = (hist[hist["date"] > cutoff - pd.Timedelta(days=28)].groupby(KEYS)["sales"].mean().rename("avg_28").reset_index())
    dates = pd.DataFrame({"date": pd.date_range(cutoff + pd.Timedelta(days=1), periods=horizon, freq="D")})
    dates["dow"] = dates["date"].dt.day_of_week
    out = dates.merge(last_week[[*KEYS, "dow", "sales"]], on="dow").rename(columns={"sales": "naive_weekly"})
    return out.drop(columns="dow").merge(avg_28, on=KEYS)