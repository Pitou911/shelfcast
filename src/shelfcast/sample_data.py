"""Demo client "PT Grocery Store", for demos and tests (no Kaggle account needed).

The business and its branding are made up, and so are the sales. Three stores, fifteen products,
four suppliers. Sales are generated with weekly, yearly and payday patterns plus promotions, so the
model has something realistic to learn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BUSINESS = "PT Grocery Store"
PO_PREFIX = "PTG"  # purchase order numbers look like PTG-20261201-01

STORES = {"Downtown": 1.4, "Riverside": 1.0, "Hillcrest": 0.7}  # store: size (sales multiplier)

SUPPLIERS = pd.DataFrame([  # who delivers, how many days after ordering, and how often we order
    ("Fresh Farms Co.", 1, 2),
    ("Valley Dairy", 1, 2),
    ("Sunrise Bakery", 1, 1),
    ("Central Wholesale", 3, 7),
], columns=["supplier", "lead_time", "order_every"])

# item: category, supplier, base daily sales, promo uplift, share of zero days,
#       unit cost, shelf price, units per case, shelf life in days (None = doesn't spoil)
PRODUCTS = {
    "Bananas (kg)":       ("Produce", "Fresh Farms Co.", 60, 0.3, 0.0, 0.45, 0.89, 18, 5),
    "Tomatoes (kg)":      ("Produce", "Fresh Farms Co.", 35, 0.3, 0.0, 0.80, 1.59, 10, 6),
    "Lettuce":            ("Produce", "Fresh Farms Co.", 20, 0.4, 0.0, 0.55, 1.29, 12, 4),
    "Milk 1L":            ("Dairy", "Valley Dairy", 80, 0.2, 0.0, 0.70, 1.15, 12, 7),
    "Yogurt 500g":        ("Dairy", "Valley Dairy", 25, 0.5, 0.0, 0.95, 1.79, 12, 14),
    "Eggs (12)":          ("Dairy", "Valley Dairy", 30, 0.3, 0.0, 1.60, 2.79, 15, 21),
    "Cheese 500g":        ("Dairy", "Valley Dairy", 10, 0.5, 0.05, 2.90, 4.99, 6, 30),
    "White Bread":        ("Bakery", "Sunrise Bakery", 50, 0.2, 0.0, 0.85, 1.69, 10, 3),
    "Bread Rolls (6)":    ("Bakery", "Sunrise Bakery", 30, 0.3, 0.0, 0.70, 1.29, 12, 2),
    "Rice 5kg":           ("Pantry", "Central Wholesale", 15, 0.3, 0.0, 3.20, 5.49, 4, None),
    "Cooking Oil 1L":     ("Pantry", "Central Wholesale", 20, 0.5, 0.0, 1.60, 2.79, 12, None),
    "Pasta 500g":         ("Pantry", "Central Wholesale", 25, 0.6, 0.0, 0.55, 0.99, 20, None),
    "Bottled Water 1.5L": ("Drinks", "Central Wholesale", 90, 0.2, 0.0, 0.25, 0.60, 12, None),
    "Coffee 200g":        ("Drinks", "Central Wholesale", 8, 0.4, 0.05, 2.80, 4.79, 12, None),
    "Laundry Soap":       ("Household", "Central Wholesale", 6, 0.5, 0.15, 2.40, 3.99, 8, None),
}


def sample_products() -> pd.DataFrame:
    """The product list a shop keeps anyway: category, supplier, cost, price, case size, shelf life."""
    return pd.DataFrame([
        {"item": item, "category": cat, "supplier": sup, "unit_cost": cost, "price": price,
         "case_size": case, "shelf_life": np.nan if life is None else float(life)}
        for item, (cat, sup, _, _, _, cost, price, case, life) in PRODUCTS.items()
    ])


def sample_suppliers() -> pd.DataFrame:
    return SUPPLIERS.copy()


def make_sample_sales(days: int = 730, end: str = "2026-11-30", seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=end, periods=days, freq="D")
    t = np.arange(days)
    weekly = np.array([0.9, 0.85, 0.9, 0.95, 1.1, 1.35, 1.25])[dates.day_of_week]
    yearly = 1 + 0.15 * np.sin(2 * np.pi * (dates.day_of_year - 300) / 365.25)
    payday = np.where((dates.day >= 28) | (dates.day <= 2) | (dates.day == 15), 1.15, 1.0)

    rows = []
    for store, size in STORES.items():
        for item, (_, _, base, uplift, zero_share, *_rest) in PRODUCTS.items():
            trend = 1 + rng.uniform(-0.15, 0.3) * t / days
            promo = (rng.random(days) < 0.08).astype(float)
            mean = base * size * weekly * yearly * payday * trend * (1 + uplift * promo)
            sales = rng.poisson(mean).astype(float)
            sales[rng.random(days) < zero_share] = 0
            rows.append(pd.DataFrame({"date": dates, "store": store, "item": item, "sales": sales, "promo": promo}))

    return pd.concat(rows, ignore_index=True)


def sample_stock(sales: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Stock on hand at the end of the sales history: between 1 and 8 days of each product's
    recent average sales, so the demo shows a realistic mix of urgent, soon and fine products."""
    recent = sales[sales["date"] > sales["date"].max() - pd.Timedelta(days=28)]
    out = recent.groupby(["store", "item"])["sales"].mean().reset_index(name="avg")
    out["on_hand"] = (out.pop("avg") * np.random.default_rng(seed).uniform(1, 8, len(out))).round()
    return out
