"""End-to-end tests of the public API, through the same Python client the store app uses."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from shelfcast.api import app
from shelfcast.client import ShelfCastClient, ShelfCastError
from shelfcast.sample_data import make_sample_sales, sample_products, sample_suppliers


@pytest.fixture(scope="module")
def api():
    return ShelfCastClient(http=TestClient(app))


@pytest.fixture(scope="module")
def trained(api):
    sales = make_sample_sales(days=200)
    return sales, api.train(sales)


def test_train_reports_honest_backtest(trained):
    sales, info = trained
    assert info["series"] == sales.groupby(["store", "item"]).ngroups
    assert info["backtest"]["shelfcast"]["WAPE"] < info["backtest"]["same_as_last_week"]["WAPE"]
    assert info["importance"]


def test_forecast_covers_every_product_and_day(api, trained):
    sales, info = trained
    fc = api.forecast(info["model_id"])
    assert len(fc) == 14 * sales.groupby(["store", "item"]).ngroups
    assert fc["date"].min() == pd.Timestamp(sales["date"].max()) + pd.Timedelta(days=1)
    assert (fc["forecast"] >= 0).all() and fc["error_std"].notna().all()


def test_orders_use_products_and_suppliers(api, trained):
    sales, info = trained
    stock = sales.groupby(["store", "item"])["sales"].mean().mul(2).round().reset_index(name="on_hand")
    plan, transfers, summary = api.orders(info["model_id"], stock, sample_products(), sample_suppliers())
    assert set(plan["supplier"]) == set(sample_suppliers()["supplier"])
    assert (plan["order_units"] % plan["case_size"] == 0).all()  # whole cases only
    assert summary["order_now"] == (plan["status"] == "order_now").sum()
    assert list(transfers.columns) == ["item", "from_store", "to_store", "units"]


def test_errors_are_clear(api, trained):
    _, info = trained
    with pytest.raises(ShelfCastError) as e:
        api.forecast("does-not-exist")
    assert e.value.status == 404
    with pytest.raises(ShelfCastError) as e:
        api.train(make_sample_sales(days=30))
    assert e.value.status == 422 and "days of history" in e.value.message
    slow = pd.DataFrame([{"supplier": "Fresh Farms Co.", "lead_time": 10, "order_every": 10}])
    with pytest.raises(ShelfCastError) as e:
        api.orders(info["model_id"], suppliers=slow)
    assert e.value.status == 422 and "horizon 28" in e.value.message


def test_delete_removes_model(api):
    info = api.train(make_sample_sales(days=150))
    api.delete(info["model_id"])
    with pytest.raises(ShelfCastError):
        api.forecast(info["model_id"])
