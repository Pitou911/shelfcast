"""Python client for the ShelfCast API: DataFrames in, DataFrames out.

    from shelfcast.client import ShelfCastClient
    api = ShelfCastClient("https://shelfcast-api.onrender.com")
    info = api.train(sales)                       # sales: date, store, item, sales[, promo]
    forecast = api.forecast(info["model_id"])
    plan, transfers, summary = api.orders(info["model_id"], stock, products, suppliers)
"""
from __future__ import annotations

import json

import httpx
import pandas as pd


class ShelfCastError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"{status}: {message}")
        self.status, self.message = status, message


def _rows(df: pd.DataFrame | None) -> list[dict]:
    """DataFrame -> JSON rows: dates as YYYY-MM-DD text, missing values as null."""
    if df is None or df.empty:
        return []
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    # pandas' JSON writer turns NaN into null and numpy numbers into plain ones, which httpx can send
    return json.loads(out.to_json(orient="records"))


class ShelfCastClient:
    def __init__(self, base_url: str = "", timeout: float = 600, http: httpx.Client | None = None):
        # Training a big history can take minutes, hence the long timeout.
        # `http` lets tests pass FastAPI's TestClient and run the API in-process.
        self.http = http or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)

    def _call(self, method: str, path: str, **kwargs):
        r = self.http.request(method, path, **kwargs)
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise ShelfCastError(r.status_code, str(detail))
        return r.json()

    def health(self) -> dict:
        return self._call("GET", "/health")

    def train(self, sales: pd.DataFrame, horizon: int = 14) -> dict:
        cols = [c for c in ["date", "store", "item", "sales", "promo"] if c in sales.columns]
        return self._call("POST", "/v1/models", json={"sales": _rows(sales[cols]), "horizon": horizon})

    def forecast(self, model_id: str, future_promo: pd.DataFrame | None = None) -> pd.DataFrame:
        rows = self._call("POST", f"/v1/models/{model_id}/forecast", json={"future_promo": _rows(future_promo)})
        return pd.DataFrame(rows).assign(date=lambda d: pd.to_datetime(d["date"]))

    def orders(self, model_id: str, stock: pd.DataFrame | None = None, products: pd.DataFrame | None = None,
               suppliers: pd.DataFrame | None = None, service_level: float = 0.95,
               future_promo: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        body = {"stock": _rows(stock), "products": _rows(products), "suppliers": _rows(suppliers),
                "service_level": service_level, "future_promo": _rows(future_promo)}
        out = self._call("POST", f"/v1/models/{model_id}/orders", json=body)
        plan = pd.DataFrame(out["lines"])
        transfers = pd.DataFrame(out["transfers"], columns=["item", "from_store", "to_store", "units"])
        return plan, transfers, {"order_date": out["order_date"], **out["summary"]}

    def delete(self, model_id: str) -> dict:
        return self._call("DELETE", f"/v1/models/{model_id}")
