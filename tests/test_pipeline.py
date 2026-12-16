import numpy as np
import pandas as pd
import pytest

from shelfcast import Forecaster, recommend_orders, standardize
from shelfcast.features import add_features, feature_columns
from shelfcast.metrics import bias, rmsle, wape
from shelfcast.sample_data import make_sample_sales


@pytest.fixture(scope="module")
def sales():
    return standardize(make_sample_sales(days=300))


def test_standardize_fills_missing_days_and_renames():
    raw = pd.DataFrame({"day": ["2024-01-01", "2024-01-03"], "shop": [1, 1], "sku": ["a", "a"], "qty": [5, 7]})
    out = standardize(raw, {"day": "date", "shop": "store", "sku": "item", "qty": "sales"})
    assert list(out["sales"]) == [5, 0, 7]
    assert (out["promo"] == 0).all()


def test_standardize_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        standardize(pd.DataFrame({"date": [], "sales": []}))


def test_features_do_not_leak_future_sales(sales):
    """Changing sales in the last `horizon` days must not change any feature on those days."""
    h = 14
    base = add_features(sales, h)
    cutoff = sales["date"].max() - pd.Timedelta(days=h)
    tampered = sales.copy()
    tampered.loc[tampered["date"] > cutoff, "sales"] *= 100
    after = add_features(tampered, h)
    cols = [c for c in feature_columns(base) if c not in ("store", "item")]
    mask = base["date"] > cutoff
    pd.testing.assert_frame_equal(base.loc[mask, cols], after.loc[mask, cols])


def test_model_beats_naive_baseline_and_forecasts_horizon(sales):
    model = Forecaster(horizon=14)
    bt = model.backtest(sales)
    assert bt["scores"]["LightGBM"]["WAPE"] < bt["scores"]["Seasonal naive"]["WAPE"]
    model.fit(sales)
    fc = model.predict(sales)
    n_series = sales.groupby(["store", "item"]).ngroups
    assert len(fc) == 14 * n_series
    assert fc["date"].min() == sales["date"].max() + pd.Timedelta(days=1)
    assert (fc["forecast"] >= 0).all() and fc["forecast"].notna().all()


def test_metrics():
    y, p = np.array([10, 0, 5]), np.array([12, 1, 4])
    assert wape(y, p) == pytest.approx(4 / 15)
    assert bias(y, p) == pytest.approx(2 / 15)
    assert rmsle(y, y) == 0


def test_reorder_logic():
    dates = pd.date_range("2025-01-01", periods=10)
    fc = pd.DataFrame({"date": list(dates) * 2, "store": "s", "item": ["a"] * 10 + ["b"] * 10, "forecast": 10.0})
    stock = pd.DataFrame({"store": ["s", "s"], "item": ["a", "b"], "on_hand": [0, 1000]})
    err = pd.DataFrame({"store": ["s", "s"], "item": ["a", "b"], "residual_std": [0.0, 0.0]})
    recs = recommend_orders(fc, stock, err, lead_time=3, review_period=7).set_index("item")
    # With no forecast error: need 3 days of lead time plus 7 days of review = 100 units
    assert recs.loc["a", "order_qty"] == 100 and recs.loc["a", "reorder_now"]
    assert recs.loc["b", "order_qty"] == 0 and not recs.loc["b", "reorder_now"]

def test_holiday_calendar_rules():
    from shelfcast.holidays import add_holiday_features, build_calendar

    holidays = pd.DataFrame({
        "date": ["2017-08-10", "2017-08-11", "2017-08-05"],
        "type": ["Holiday", "Transfer", "Holiday"],
        "locale": ["National", "National", "Local"],
        "locale_name": ["Ecuador", "Ecuador", "Esmeraldas"],
        "transferred": [True, False, False],
    })
    stores = pd.DataFrame({"store_nbr": [1, 2], "city": ["Quito", "Esmeraldas"], "state": ["Pichincha", "Esmeraldas"]})
    cal = build_calendar(holidays, stores)

    days = pd.DataFrame({"store": ["1", "2"] * 3, "date": pd.to_datetime(["2017-08-05"] * 2 + ["2017-08-09"] * 2
                                                                         + ["2017-08-10"] * 2)})
    out = add_holiday_features(days, cal).set_index(["store", "date"])
    # A moved holiday is a normal day on its original date
    assert out.loc[("1", pd.Timestamp("2017-08-10")), "hol_national"] == 0
    # A city holiday only applies to stores in that city
    assert out.loc[("2", pd.Timestamp("2017-08-05")), "hol_local"] == 1
    assert out.loc[("1", pd.Timestamp("2017-08-05")), "hol_local"] == 0
    # Countdown to the real day off (the 11th)
    assert out.loc[("1", pd.Timestamp("2017-08-09")), "days_to_holiday"] == 2


def _flat_forecast(items, per_day=10.0, days=14, store="s"):
    dates = pd.date_range("2025-01-01", periods=days)
    return pd.DataFrame([{"date": d, "store": store, "item": i, "forecast": per_day} for i in items for d in dates])


def test_orders_round_up_to_whole_cases_and_are_priced():
    from shelfcast.catalog import plan_orders

    fc = _flat_forecast(["rice"])
    stock = pd.DataFrame({"store": ["s"], "item": ["rice"], "on_hand": [0]})
    err = pd.DataFrame({"store": ["s"], "item": ["rice"], "residual_std": [0.0]})
    products = pd.DataFrame([{"item": "rice", "category": "Pantry", "supplier": "W", "unit_cost": 2.0,
                              "price": 3.0, "case_size": 12, "shelf_life": np.nan}])
    suppliers = pd.DataFrame([{"supplier": "W", "lead_time": 3, "order_every": 7}])
    row = plan_orders(fc, stock, err, products, suppliers).iloc[0]
    # Needs 100 units (10 days x 10); cases of 12 -> 9 cases = 108 units at $2
    assert row["order_cases"] == 9 and row["order_units"] == 108 and row["order_cost"] == 216


def test_fresh_food_order_is_capped_and_spoilage_flagged():
    from shelfcast.catalog import plan_orders, suggest_transfers

    fc = pd.concat([_flat_forecast(["bread"], store="a"), _flat_forecast(["bread"], store="b")])
    stock = pd.DataFrame({"store": ["a", "b"], "item": ["bread", "bread"], "on_hand": [0, 50]})
    err = pd.DataFrame({"store": ["a", "b"], "item": ["bread", "bread"], "residual_std": [0.0, 0.0]})
    products = pd.DataFrame([{"item": "bread", "category": "Bakery", "supplier": "B", "unit_cost": 1.0,
                              "price": 2.0, "case_size": 1, "shelf_life": 2}])
    # Ordering every 7 days would mean 70 loaves, but bread only lasts 2 days: order 20 at most
    suppliers = pd.DataFrame([{"supplier": "B", "lead_time": 1, "order_every": 7}])
    plan = plan_orders(fc, stock, err, products, suppliers).set_index("store")
    assert plan.loc["a", "order_units"] == 20 and plan.loc["a", "capped"]
    # Store b has 50 loaves but sells 20 in two days: 30 will spoil
    assert plan.loc["b", "at_risk_units"] == 30 and plan.loc["b", "at_risk_value"] == 30
    moves = suggest_transfers(plan.reset_index())
    assert moves.iloc[0].to_dict() == {"item": "bread", "from_store": "b", "to_store": "a", "units": 20}
