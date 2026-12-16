"""Turn "how many units should we order" into orders a grocery business can actually place.

The forecast and the reorder-point policy (inventory.py) answer "how many units". A real shop
also needs to know:

    who to order from   each supplier has its own delivery time and order schedule
    how to order it     suppliers sell whole cases, not single units
    what it costs       so the owner can check the order against the budget
    what will spoil     fresh food that won't sell before it goes off is money thrown away

This module adds those, using two small tables the shop keeps anyway: products and suppliers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .inventory import recommend_orders

KEYS = ["store", "item"]
PRODUCT_COLUMNS = ["item", "category", "supplier", "unit_cost", "price", "case_size", "shelf_life"]
SUPPLIER_COLUMNS = ["supplier", "lead_time", "order_every"]
DEFAULT_SUPPLIER, DEFAULT_LEAD_TIME, DEFAULT_ORDER_EVERY = "Main supplier", 3, 7


def complete_products(products: pd.DataFrame | None, items) -> pd.DataFrame:
    """One row per product that has sales. Products we know nothing about get neutral defaults:
    the default supplier, cases of 1, no price, and no shelf life (never spoils)."""
    products = pd.DataFrame(columns=PRODUCT_COLUMNS) if products is None else products[PRODUCT_COLUMNS]
    known = products[products["item"].isin(items)]
    missing = sorted(set(items) - set(known["item"]))
    extra = pd.DataFrame({"item": missing, "category": "Other", "supplier": DEFAULT_SUPPLIER,
                          "unit_cost": np.nan, "price": np.nan, "case_size": 1.0, "shelf_life": np.nan})
    out = pd.concat([df for df in (known, extra) if len(df)], ignore_index=True)
    for c in ["unit_cost", "price", "case_size", "shelf_life"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["case_size"] = out["case_size"].fillna(1).clip(lower=1)
    return out


def complete_suppliers(suppliers: pd.DataFrame | None, names) -> pd.DataFrame:
    """One row per supplier that products point to; unknown suppliers get the default schedule."""
    suppliers = pd.DataFrame(columns=SUPPLIER_COLUMNS) if suppliers is None else suppliers[SUPPLIER_COLUMNS]
    known = suppliers[suppliers["supplier"].isin(names)]
    missing = sorted(set(names) - set(known["supplier"]))
    extra = pd.DataFrame({"supplier": missing, "lead_time": DEFAULT_LEAD_TIME, "order_every": DEFAULT_ORDER_EVERY})
    out = pd.concat([df for df in (known, extra) if len(df)], ignore_index=True)
    for c in ["lead_time", "order_every"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").fillna(1).clip(lower=1).astype(int)
    return out


def horizon_for(suppliers: pd.DataFrame) -> int:
    """How many days to forecast: enough to cover the slowest supplier's delivery time plus order cycle."""
    longest = int((suppliers["lead_time"] + suppliers["order_every"]).max()) if len(suppliers) else 0
    return 14 if longest <= 14 else 28


def plan_orders(
    forecast: pd.DataFrame,
    on_hand: pd.DataFrame,
    residual_std: pd.DataFrame | None,
    products: pd.DataFrame | None,
    suppliers: pd.DataFrame | None,
    service_level: float = 0.95,
) -> pd.DataFrame:
    """One row per store and product: what to order, in cases, from whom, at what cost,
    and how much of the current stock is likely to spoil."""
    products = complete_products(products, forecast["item"].unique())
    suppliers = complete_suppliers(suppliers, products["supplier"].unique())

    # 1. Units needed, using each supplier's own delivery time and order schedule
    parts = []
    for sup in suppliers.itertuples(index=False):
        f = forecast[forecast["item"].isin(products.loc[products["supplier"] == sup.supplier, "item"])]
        if len(f):
            r = recommend_orders(f, on_hand, residual_std, sup.lead_time, sup.order_every, service_level)
            parts.append(r.assign(supplier=sup.supplier, lead_time=sup.lead_time, order_every=sup.order_every))
    plan = pd.concat(parts, ignore_index=True).merge(products.drop(columns="supplier"), on="item", how="left")

    # 2. Expected sales inside two windows, from the daily forecast (day 0 = tomorrow):
    #    - before stock on the shelf today goes off (we assume it is fresh, so this is a best case)
    #    - before a delivery arriving after the lead time goes off
    f = forecast.sort_values("date").copy()
    f["day"] = f.groupby(KEYS).cumcount()
    horizon = int(f["day"].max()) + 1
    f = f.merge(plan[[*KEYS, "lead_time", "shelf_life"]], on=KEYS)
    life = f["shelf_life"]
    in_today = f["day"] < life
    in_delivery = (f["day"] >= f["lead_time"]) & (f["day"] < f["lead_time"] + life)
    windows = (f.assign(today=f["forecast"].where(in_today, 0.0), delivery=f["forecast"].where(in_delivery, 0.0))
               .groupby(KEYS)[["today", "delivery"]].sum()
               .rename(columns={"today": "sells_in_shelf_life", "delivery": "delivery_can_sell"}))
    plan = plan.merge(windows.reset_index(), on=KEYS, how="left")

    # 3. Spoilage risk: stock beyond what sells within its shelf life.
    #    Only judged when the shelf life fits inside the forecast.
    judge_spoilage = plan["shelf_life"].notna() & (plan["shelf_life"] <= horizon)
    plan["at_risk_units"] = np.where(judge_spoilage,
                                     np.floor(np.maximum(0, plan["on_hand"] - plan["sells_in_shelf_life"])), 0.0)

    # 4. Don't order fresh food that would go off before it sells. Whatever is left when the
    #    delivery arrives sells first, so the delivery only needs to cover the rest.
    cap_known = plan["shelf_life"].notna() & (plan["lead_time"] + plan["shelf_life"] <= horizon)
    left_at_delivery = np.maximum(0, plan["on_hand"] - plan["lead_time_demand"])
    useful = np.maximum(0, plan["delivery_can_sell"] - left_at_delivery)
    plan["capped"] = cap_known & (plan["order_qty"] > useful)
    units = np.where(cap_known, np.minimum(plan["order_qty"], useful), plan["order_qty"])

    # 5. Suppliers sell whole cases: round up, then price the order
    plan["order_cases"] = np.ceil(units / plan["case_size"])
    plan["order_units"] = plan["order_cases"] * plan["case_size"]
    plan["order_cost"] = plan["order_units"] * plan["unit_cost"]
    plan["at_risk_value"] = plan["at_risk_units"] * plan["unit_cost"]
    plan["reorder_now"] = plan["reorder_now"] & (plan["order_units"] > 0)

    return plan.sort_values(["reorder_now", "order_units", "supplier"],
                            ascending=[False, False, True]).reset_index(drop=True)


def suggest_transfers(plan: pd.DataFrame) -> pd.DataFrame:
    """Fresh stock that will spoil in one store while another store is about to order the same
    product: moving it is cheaper than ordering more and throwing the rest away."""
    moves = []
    for item, g in plan.groupby("item"):
        spare = {r.store: r.at_risk_units for r in g.itertuples() if r.at_risk_units >= 1}
        need = {r.store: r.order_units for r in g.itertuples() if r.order_units > 0}
        for src in sorted(spare, key=spare.get, reverse=True):
            for dst in sorted(need, key=need.get, reverse=True):
                qty = min(spare[src], need[dst])
                if src != dst and qty >= 1:
                    moves.append({"item": item, "from_store": src, "to_store": dst, "units": qty})
                    spare[src] -= qty
                    need[dst] -= qty
    return pd.DataFrame(moves, columns=["item", "from_store", "to_store", "units"])
