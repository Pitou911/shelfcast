"""ShelfCast public API: send your sales history, get forecasts and supplier-ready orders back.

    uvicorn shelfcast.api:app --reload          # then open http://localhost:8000/docs

How a client uses it:
    1. POST /v1/models                   sales history in -> a model trained on YOUR products (model_id)
    2. POST /v1/models/{id}/forecast     daily forecast per store and product
    3. POST /v1/models/{id}/orders       stock, products, suppliers in -> what to order, in cases, at what cost

Why a model per client: a model trained on one business's products can't forecast another's.
Each client's model learns its own stores and products, and is deleted after MODEL_TTL_HOURS.

Because the API is public and free, it protects itself: a size limit on uploads, a per-IP rate limit,
at most two trainings at a time, and a cap on how many models are kept in memory.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections import OrderedDict, defaultdict, deque
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from .catalog import complete_suppliers, plan_orders, suggest_transfers
from .data import standardize
from .model import Forecaster
from .sample_data import make_sample_sales, sample_products, sample_suppliers

VERSION = "1.0.0"
MAX_ROWS = int(os.getenv("SHELFCAST_MAX_ROWS", "300000"))
MAX_MODELS = int(os.getenv("SHELFCAST_MAX_MODELS", "20"))
MODEL_TTL_HOURS = int(os.getenv("SHELFCAST_MODEL_TTL_HOURS", "24"))
RATE_LIMIT_PER_MINUTE = int(os.getenv("SHELFCAST_RATE_LIMIT", "30"))
TRAINING_SLOTS = threading.BoundedSemaphore(int(os.getenv("SHELFCAST_TRAINING_SLOTS", "2")))

app = FastAPI(
    title="ShelfCast API",
    version=VERSION,
    description=(
        "Demand forecasting and purchase orders for retail stores. Send daily sales history to train a model "
        "on your own products, then ask for forecasts and order recommendations.\n\n"
        "**Try it:** `GET /v1/demo` returns a ready-made example business you can send straight to "
        "`POST /v1/models`.\n\n"
        f"Free and public: up to {MAX_ROWS:,} sales rows per model, {RATE_LIMIT_PER_MINUTE} requests per minute, "
        f"and models (with the data they were trained on) are deleted after {MODEL_TTL_HOURS} hours."
    ),
)
# Public API with no cookies or logins, so any website may call it from the browser
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ---------------- request and response shapes ----------------
class SaleRow(BaseModel):
    date: date
    store: str
    item: str
    sales: float = Field(ge=0)
    promo: float = 0.0


class TrainRequest(BaseModel):
    sales: list[SaleRow] = Field(min_length=1, description="Daily units sold per store and product")
    horizon: Literal[14, 28] = Field(14, description="Days to forecast. Use 28 if a supplier's delivery time "
                                                     "plus order cycle is longer than 14 days.")


class TrainResponse(BaseModel):
    model_id: str
    series: int
    days: int
    first_date: date
    last_date: date
    horizon: int
    backtest_cutoff: date
    backtest: dict[str, dict[str, float]] = Field(description="Error on the last `horizon` days, held out "
                                                              "from training, against two simple baselines")
    importance: dict[str, float] = Field(description="Share of model splits per feature (top 15)")
    expires_in_hours: int


class PromoRow(BaseModel):
    date: date
    store: str
    item: str
    promo: float = Field(ge=0)


class ForecastRequest(BaseModel):
    future_promo: list[PromoRow] = Field(default_factory=list, description="Promotions planned in the forecast "
                                                                           "period, if any")


class ForecastRow(BaseModel):
    date: date
    store: str
    item: str
    forecast: float
    error_std: float = Field(description="Typical daily forecast error for this product, from the backtest")


class StockRow(BaseModel):
    store: str
    item: str
    on_hand: float = Field(ge=0)


class ProductRow(BaseModel):
    item: str
    category: str = "Other"
    supplier: str = "Main supplier"
    unit_cost: float | None = Field(None, ge=0)
    price: float | None = Field(None, ge=0)
    case_size: float = Field(1, ge=1)
    shelf_life: float | None = Field(None, ge=1, description="Days; leave empty if it doesn't spoil")


class SupplierRow(BaseModel):
    supplier: str
    lead_time: int = Field(ge=1, le=28, description="Days from ordering to delivery")
    order_every: int = Field(ge=1, le=28, description="Days between orders")


class OrdersRequest(ForecastRequest):
    stock: list[StockRow] = Field(default_factory=list, description="Current stock; missing products count as 0")
    products: list[ProductRow] = Field(default_factory=list)
    suppliers: list[SupplierRow] = Field(default_factory=list)
    service_level: float = Field(0.95, ge=0.5, lt=1, description="Target chance of not running out")


# ---------------- trained models, kept in memory ----------------
class Entry:
    def __init__(self, model: Forecaster, history: pd.DataFrame):
        self.model, self.history, self.created = model, history, time.time()


MODELS: OrderedDict[str, Entry] = OrderedDict()
MODELS_LOCK = threading.Lock()


def _cleanup() -> None:
    """Drop expired models, then the oldest ones beyond MAX_MODELS."""
    cutoff = time.time() - MODEL_TTL_HOURS * 3600
    with MODELS_LOCK:
        for key in [k for k, e in MODELS.items() if e.created < cutoff]:
            del MODELS[key]
        while len(MODELS) > MAX_MODELS:
            MODELS.popitem(last=False)


def _get(model_id: str) -> Entry:
    _cleanup()
    with MODELS_LOCK:
        entry = MODELS.get(model_id)
    if entry is None:
        raise HTTPException(404, f"Model {model_id} not found. Models expire after {MODEL_TTL_HOURS} hours: "
                                 "train a new one with POST /v1/models.")
    return entry


def _records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe rows (JSON has no NaN or infinity, so those become null)."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%d")
    out = out.replace([np.inf, -np.inf], np.nan)
    # Round-trip through pandas' JSON writer: it turns NaN into null and numpy types into plain numbers
    return json.loads(out.to_json(orient="records", double_precision=6))


def _promo_frame(rows: list[PromoRow]) -> pd.DataFrame | None:
    if not rows:
        return None
    return pd.DataFrame([r.model_dump() for r in rows]).assign(date=lambda d: pd.to_datetime(d["date"]))


def _forecast(entry: Entry, promo: list[PromoRow]) -> pd.DataFrame:
    fc = entry.model.predict(entry.history, future_promo=_promo_frame(promo))
    return fc.merge(entry.model.residual_std, on=["store", "item"], how="left").rename(
        columns={"residual_std": "error_std"}).fillna({"error_std": 0.0})


# ---------------- rate limit ----------------
HITS: dict[str, deque] = defaultdict(deque)


@app.middleware("http")
async def rate_limit(request: Request, call_next):
    if request.method == "POST":
        # Behind a proxy (Hugging Face, Render...) the caller's address is the first X-Forwarded-For entry
        ip = request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0]
        now, hits = time.time(), HITS[ip.strip()]
        while hits and hits[0] < now - 60:
            hits.popleft()
        if len(hits) >= RATE_LIMIT_PER_MINUTE:
            return JSONResponse({"detail": f"Rate limit: {RATE_LIMIT_PER_MINUTE} requests per minute."},
                                status_code=429, headers={"Retry-After": "60"})
        hits.append(now)
    return await call_next(request)


# ---------------- endpoints ----------------
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health", tags=["info"])
def health():
    _cleanup()
    return {"status": "ok", "version": VERSION, "models_in_memory": len(MODELS)}


@app.get("/v1/demo", tags=["info"])
def demo(days: int = 400):
    """A ready-made example business (the PT Grocery Store demo): sales history, products, suppliers and
    current stock, in exactly the shapes the other endpoints expect."""
    days = int(np.clip(days, 120, 730))
    sales = make_sample_sales(days=days)
    last = sales[sales["date"] > sales["date"].max() - pd.Timedelta(days=28)]
    stock = last.groupby(["store", "item"])["sales"].mean().mul(4).round().reset_index(name="on_hand")
    return {"sales": _records(sales), "products": _records(sample_products()),
            "suppliers": _records(sample_suppliers()), "stock": _records(stock)}


@app.post("/v1/models", response_model=TrainResponse, tags=["models"])
def train(req: TrainRequest):
    """Train a model on your sales history. Takes from a few seconds to a few minutes, depending on size."""
    if len(req.sales) > MAX_ROWS:
        raise HTTPException(413, f"Too many rows: {len(req.sales):,}. The free API accepts up to {MAX_ROWS:,}.")
    df = standardize(pd.DataFrame([r.model_dump() for r in req.sales]))
    days, h = df["date"].nunique(), req.horizon
    if days < 3 * h + 60:
        raise HTTPException(422, f"Needs at least {3 * h + 60} days of history for a {h}-day forecast; got {days}.")
    if not TRAINING_SLOTS.acquire(blocking=False):
        raise HTTPException(503, "The server is busy training other models. Try again in a minute.",
                            headers={"Retry-After": "60"})
    try:
        model = Forecaster(horizon=h)
        bt = model.backtest(df)
        model.fit(df)
    finally:
        TRAINING_SLOTS.release()

    model_id = uuid.uuid4().hex[:12]
    with MODELS_LOCK:
        MODELS[model_id] = Entry(model, df)
    _cleanup()
    importance = (bt["importance"] / max(bt["importance"].sum(), 1)).head(15)
    names = {"LightGBM": "shelfcast", "Seasonal naive": "same_as_last_week", "28-day average": "average_28_days"}
    return TrainResponse(
        model_id=model_id, series=int(df.groupby(["store", "item"]).ngroups), days=int(days),
        first_date=df["date"].min().date(), last_date=df["date"].max().date(), horizon=h,
        backtest_cutoff=bt["cutoff"].date(),
        backtest={names[k]: {m: round(float(v), 4) for m, v in s.items()} for k, s in bt["scores"].items()},
        importance={k: round(float(v), 4) for k, v in importance.items()}, expires_in_hours=MODEL_TTL_HOURS,
    )


@app.get("/v1/models/{model_id}", tags=["models"])
def model_info(model_id: str):
    entry = _get(model_id)
    left = MODEL_TTL_HOURS * 3600 - (time.time() - entry.created)
    return {"model_id": model_id, "horizon": entry.model.horizon, "last_date": entry.history["date"].max().date(),
            "series": int(entry.history.groupby(["store", "item"]).ngroups), "expires_in_minutes": int(left // 60)}


@app.delete("/v1/models/{model_id}", tags=["models"])
def delete_model(model_id: str):
    """Delete a model and the sales data it was trained on, straight away."""
    _get(model_id)
    with MODELS_LOCK:
        MODELS.pop(model_id, None)
    return {"deleted": model_id}


@app.post("/v1/models/{model_id}/forecast", response_model=list[ForecastRow], tags=["forecasts"])
def forecast(model_id: str, req: ForecastRequest | None = None):
    """Daily forecast for every store and product, starting the day after the last sales date."""
    fc = _forecast(_get(model_id), (req or ForecastRequest()).future_promo)
    return _records(fc[["date", "store", "item", "forecast", "error_std"]])


@app.post("/v1/models/{model_id}/orders", tags=["orders"])
def orders(model_id: str, req: OrdersRequest):
    """What to order today: per supplier schedule, in whole cases, with costs, a shelf-life cap for fresh
    products, spoilage warnings and suggested transfers between stores."""
    entry = _get(model_id)
    suppliers = pd.DataFrame([s.model_dump() for s in req.suppliers]) if req.suppliers else None
    products = pd.DataFrame([p.model_dump() for p in req.products]) if req.products else None
    if suppliers is not None:
        longest = int(complete_suppliers(suppliers, suppliers["supplier"]).eval("lead_time + order_every").max())
        if longest > entry.model.horizon:
            raise HTTPException(422, f"A supplier needs {longest} days covered but this model forecasts "
                                     f"{entry.model.horizon}. Train with horizon 28.")
    stock = (pd.DataFrame([s.model_dump() for s in req.stock]) if req.stock
             else pd.DataFrame(columns=["store", "item", "on_hand"]))

    fc = _forecast(entry, req.future_promo)
    plan = plan_orders(fc, stock, entry.model.residual_std, products, suppliers, req.service_level)
    plan["status"] = np.where(plan["reorder_now"], "order_now", np.where(plan["order_units"] > 0, "order_soon", "ok"))
    now = plan[plan["reorder_now"]]
    columns = ["store", "item", "supplier", "status", "on_hand", "days_of_cover", "lead_time", "order_every",
               "reorder_point", "order_cases", "case_size", "order_units", "unit_cost", "order_cost", "capped",
               "shelf_life", "sells_in_shelf_life", "at_risk_units", "at_risk_value"]
    return {
        "order_date": (entry.history["date"].max() + pd.Timedelta(days=1)).date(),
        "summary": {
            "products": len(plan), "order_now": len(now), "suppliers": int(now["supplier"].nunique()),
            "cases": float(now["order_cases"].sum()), "cost": float(now["order_cost"].sum(min_count=1))
            if now["order_cost"].notna().any() else None,
            "at_risk_units": float(plan["at_risk_units"].sum()),
            "at_risk_value": float(plan["at_risk_value"].sum()) if plan["at_risk_value"].notna().any() else None,
        },
        "lines": _records(plan[columns]),
        "transfers": _records(suggest_transfers(plan)),
    }
