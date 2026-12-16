"""ShelfCast web app: daily sales in, supplier-ready purchase orders and spoilage warnings out.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import base64
import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
# Streamlit Cloud keeps imported modules in memory between code updates: drop old copies of our own
# package so a push that changes src/ is always picked up
for _name in [m for m in sys.modules if m == "shelfcast" or m.startswith("shelfcast.")]:
    del sys.modules[_name]
from shelfcast import Forecaster, standardize  # noqa: E402
from shelfcast.catalog import (complete_products, complete_suppliers, horizon_for,  # noqa: E402
                               plan_orders, suggest_transfers)
from shelfcast.client import ShelfCastClient, ShelfCastError  # noqa: E402
from shelfcast.inventory import z_score  # noqa: E402
from shelfcast.sample_data import (BUSINESS, PO_PREFIX, make_sample_sales, sample_products,  # noqa: E402
                                   sample_stock, sample_suppliers)

INK, GREY, LIGHT, LINE, URGENT, SOON = "#111111", "#71717a", "#a1a1aa", "#e4e4e7", "#c2410c", "#a16207"
FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'

ASSETS = Path(__file__).resolve().parent / "assets"
st.set_page_config(page_title=f"{BUSINESS} · Inventory", page_icon=str(ASSETS / "pt_grocery_icon.png"), layout="wide")
st.markdown(f"""
<style>
html, body, .stApp, .stMarkdown, button, input, textarea, select {{ font-family: {FONT}; }}
header[data-testid="stHeader"], footer, #MainMenu {{ display: none; }}
.block-container {{ padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1100px; }}
h1 {{ font-size: 1.25rem !important; font-weight: 700 !important; padding: 0 !important; margin: 0 !important; }}
.brand img {{ height: 44px; display: block; }}
.byline {{ color: {GREY}; font-size: .85rem; margin: .35rem 0 0; }}
.summary {{ font-size: 1.15rem; margin: .25rem 0 0; }}
.summary b {{ color: {URGENT}; }}
.summary.ok b {{ color: {INK}; }}
.warn {{ font-size: 1rem; margin: .2rem 0 0; color: {SOON}; }}
.sub {{ color: {GREY}; font-size: .9rem; margin: .15rem 0 0; }}
.supplier {{ font-size: 1rem; margin: 1.25rem 0 .35rem; }}
.supplier span {{ color: {GREY}; font-size: .9rem; }}
hr {{ margin: .75rem 0 1rem !important; border-color: {LINE} !important; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 1.25rem; }}
.stTabs [data-baseweb="tab"] {{ font-size: .95rem; padding: .5rem 0; }}
div[data-testid="stExpander"] details {{ border-color: {LINE}; border-radius: 6px; }}
</style>
""", unsafe_allow_html=True)

FEATURE_NAMES = {
    "store": "Store", "item": "Product", "promo_log": "Promotion that day", "dayofweek": "Day of week",
    "day": "Day of month", "month": "Month", "weekofyear": "Week of year", "is_month_end": "Last day of month",
    "days_to_month_end": "Days to month end", "roll_mean_7": "Average, last 7 days",
    "roll_mean_14": "Average, last 14 days", "roll_mean_28": "Average, last 28 days",
    "roll_mean_56": "Average, last 56 days", "roll_mean_112": "Average, last 112 days",
    "roll_std_28": "Variability, last 28 days", "ewm_14": "Weighted recent average",
    "zero_share_28": "Share of days with no sales", "weekday_mean_4": "Same weekday, last 4 weeks",
    "lag_364": "Same day last year", "trend_7_56": "Recent vs. longer-term level",
    "hol_national": "National holiday", "hol_local": "Local holiday", "hol_event": "Special event",
    "hol_workday": "Make-up working day", "days_to_holiday": "Days until a holiday",
    "days_since_holiday": "Days since a holiday",
}


def nice_feature(name: str) -> str:
    if name.startswith("lag_") and name not in FEATURE_NAMES:
        return f"Same weekday, {int(name[4:]) // 7} weeks earlier"
    return FEATURE_NAMES.get(name, name)


def money(v: float) -> str:
    return "–" if pd.isna(v) else f"${v:,.0f}"


def day_word(n: int) -> str:
    return f"{n} day" if n == 1 else f"{n} days"


@st.cache_data(show_spinner=False)
def sample_data() -> pd.DataFrame:
    return standardize(make_sample_sales())


# Two ways to run: with SHELFCAST_API_URL set, the app is a pure client of the ShelfCast API and holds no
# model; without it, it trains locally (handy for development and for running without internet).
API_URL = os.getenv("SHELFCAST_API_URL", "").strip()


@st.cache_resource(show_spinner=False)
def train(df: pd.DataFrame, horizon: int):
    """Returns (model, backtest, forecast) with the same shapes in both modes."""
    if not API_URL:
        model = Forecaster(horizon=horizon)
        bt = model.backtest(df)
        model.fit(df)
        bt["importance_total"] = bt["importance"].sum()
        return model, bt, model.predict(df)

    api = ShelfCastClient(API_URL)
    info = api.train(df, horizon)
    fc = api.forecast(info["model_id"])
    names = {"shelfcast": "LightGBM", "same_as_last_week": "Seasonal naive", "average_28_days": "28-day average"}
    bt = {"scores": {names[k]: v for k, v in info["backtest"].items()},
          "importance": pd.Series(info["importance"]), "importance_total": 1.0,  # already shares of the total
          "cutoff": pd.Timestamp(info["backtest_cutoff"])}
    errors = fc.drop_duplicates(["store", "item"])[["store", "item", "error_std"]]
    model = SimpleNamespace(model_id=info["model_id"], residual_std=errors.rename(columns={"error_std": "residual_std"}))
    return model, bt, fc.drop(columns="error_std")


def make_plan(model, forecast, stock, products, suppliers, service) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Orders and store-to-store transfers, computed here or by the API."""
    if not API_URL:
        plan = plan_orders(forecast, stock, model.residual_std, products, suppliers, service)
        return plan, suggest_transfers(plan)
    plan, moves, _ = ShelfCastClient(API_URL).orders(model.model_id, stock, products, suppliers, service)
    plan["reorder_now"] = plan["status"].eq("order_now")
    plan["capped"] = plan["capped"].astype(bool)
    return plan, moves


@st.cache_data(show_spinner=False)
def example_files() -> dict[str, pd.DataFrame]:
    """The demo shop as the four files the upload screen accepts (same as scripts/make_demo_csvs.py)."""
    sales = make_sample_sales()
    return {"sales.csv": sales.assign(date=sales["date"].dt.strftime("%Y-%m-%d")),
            "stock.csv": sample_stock(sales), "products.csv": sample_products(),
            "suppliers.csv": sample_suppliers()}


def read_optional(upload, required: list[str], label: str) -> pd.DataFrame | None:
    """Read an optional CSV and check it has the columns we need; show a clear error if not."""
    if upload is None:
        return None
    try:
        df = pd.read_csv(upload)
    except Exception as e:
        st.error(f"Could not read the {label} file: {e}")
        return None
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error(f"The {label} file needs the columns {required}. Missing: {missing}.")
        return None
    for c in ["store", "item", "supplier"]:
        if c in df.columns:
            df[c] = df[c].astype(str)
    return df


def editable(name: str, default: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """A table the user edits further down the page. Returns its current values, including
    edits made on the previous run, and the key to give the data_editor that shows it."""
    if name not in st.session_state:
        st.session_state[name] = default.reset_index(drop=True)
    key = f"editor_{name}"
    table = st.session_state[name].copy()
    for row, changes in st.session_state.get(key, {}).get("edited_rows", {}).items():
        for col, val in changes.items():
            table.loc[int(row), col] = val
    return table, key


def chart_layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                      paper_bgcolor="white", plot_bgcolor="white", font=dict(family=FONT, color=INK, size=13),
                      showlegend=False, xaxis=dict(showgrid=False, linecolor=LINE),
                      yaxis=dict(gridcolor=LINE, zeroline=False))
    return fig


def full_height(rows: int, max_rows: int = 60) -> int:
    """Row height 35px + header, +3px so the table never needs an inner scrollbar."""
    return 35 * (min(rows, max_rows) + 1) + 3


# ---------------- header: name, client, data source ----------------
left, right = st.columns([4, 1.4], vertical_alignment="center")
source = right.segmented_control("Data", ["Demo data", "Upload CSV"], default="Demo data",
                                 label_visibility="collapsed") or "Demo data"

df = None
if source == "Demo data":
    # The client's own brand on top, as in a white-label product; ShelfCast stays in the byline
    logo = base64.b64encode((ASSETS / "pt_grocery_logo.svg").read_bytes()).decode()
    left.markdown(f'<div class="brand"><img src="data:image/svg+xml;base64,{logo}" alt="{BUSINESS}"></div>'
                  f'<p class="byline">Inventory planning · Downtown, Riverside, Hillcrest · powered by ShelfCast{" API" if API_URL else ""}</p>',
                  unsafe_allow_html=True)
    df = sample_data()
else:
    left.title("ShelfCast")
    st.markdown("---")
    upload = st.file_uploader("1. Sales history (required): one row per day, store and product", type="csv")
    o1, o2, o3 = st.columns(3)
    up_stock = o1.file_uploader("2. Stock on hand (optional)", type="csv",
                                help="store, item, on_hand. Without it, orders wait until you enter stock counts.")
    up_products = o2.file_uploader("3. Products (optional)", type="csv",
                                   help="item, category, supplier, unit_cost, price, case_size, shelf_life")
    up_suppliers = o3.file_uploader("4. Suppliers (optional)", type="csv",
                                    help="supplier, lead_time, order_every")
    with st.expander("Example files: a complete test shop to download and upload"):
        st.caption("The PT Grocery Store demo as four CSV files. Download them, then upload them above.")
        e = st.columns(4)
        for col, (name, frame) in zip(e, example_files().items()):
            col.download_button(name, frame.to_csv(index=False), name, width="stretch")
    if upload is not None:
        raw = pd.read_csv(upload)
        cols = list(raw.columns)

        def pick(container, label: str, guess: str, optional: bool = False):
            options = (["(none)"] if optional else []) + cols
            return container.selectbox(label, options, index=options.index(guess) if guess in options else 0)

        m = st.columns(5)
        mapping = {pick(m[0], "Date column", "date"): "date", pick(m[1], "Store column", "store"): "store",
                   pick(m[2], "Product column", "item"): "item", pick(m[3], "Units sold column", "sales"): "sales"}
        promo_col = pick(m[4], "Promotion column", "promo", optional=True)
        if promo_col != "(none)":
            mapping[promo_col] = "promo"
        try:
            df = standardize(raw, mapping)
        except Exception as e:  # show bad uploads to the user instead of crashing
            st.error(f"Could not read the file: {e}")

if df is None:
    st.stop()

# ---------------- the shop's own tables: products, suppliers, stock ----------------
# Each set of data (and each set of uploaded files) gets its own copies, so switching keeps both.
demo = source == "Demo data"
pairs = df[["store", "item"]].drop_duplicates().reset_index(drop=True)
items = sorted(df["item"].unique())
if demo:
    stock_in, products_in, suppliers_in = sample_stock(df), sample_products(), sample_suppliers()
    files_id = "demo"
else:
    stock_in = read_optional(up_stock, ["store", "item", "on_hand"], "stock")
    products_in = read_optional(up_products, ["item"], "products")
    suppliers_in = read_optional(up_suppliers, ["supplier", "lead_time", "order_every"], "suppliers")
    files_id = hashlib.md5(b"".join(f.getvalue() for f in (up_stock, up_products, up_suppliers) if f)).hexdigest()[:8]
data_id = f"{abs(hash(tuple(pairs.itertuples(index=False))))}_{files_id}"

products, products_key = editable(f"products_{data_id}", complete_products(products_in, items))
suppliers, suppliers_key = editable(f"suppliers_{data_id}",
                                    complete_suppliers(suppliers_in, products["supplier"].unique()))
suppliers = complete_suppliers(suppliers, products["supplier"].unique())  # a product may name a new supplier

# Stock is never invented for uploaded data: products without a count stay empty ("Count stock")
stock_default = pairs.merge(stock_in[["store", "item", "on_hand"]] if stock_in is not None
                            else pd.DataFrame(columns=["store", "item", "on_hand"]), on=["store", "item"], how="left")
stock_default["on_hand"] = pd.to_numeric(stock_default["on_hand"], errors="coerce")
stock, stock_key = editable(f"stock_{data_id}", stock_default)
stock["on_hand"] = pd.to_numeric(stock["on_hand"], errors="coerce")
counted = stock.dropna(subset=["on_hand"])

# ---------------- forecast + plan ----------------
s1, _ = st.columns([1, 3])
service = s1.selectbox("In-stock target", [0.90, 0.95, 0.98, 0.99], index=1, format_func=lambda v: f"{v:.0%}",
                       help="How often a product should still be on the shelf when the next delivery arrives.")
horizon = horizon_for(suppliers)

days = df["date"].nunique()
if days < 3 * horizon + 60:
    st.error(f"Needs at least {3 * horizon + 60} days of sales history. This file has {days}.")
    st.stop()

with st.spinner("Training on your sales history..."):
    try:
        model, bt, forecast = train(df, horizon)
        plan, _ = make_plan(model, forecast, counted, products, suppliers, service)  # urgent first
    except ShelfCastError as e:
        if e.status == 404:  # the API deletes models after a day: train a fresh one
            train.clear()
            st.rerun()
        st.error(f"The ShelfCast API returned an error: {e.message}")
        st.stop()
    except httpx.HTTPError as e:  # API down, asleep too long, or no internet
        st.error(f"Could not reach the ShelfCast API at {API_URL}: {e}")
        st.stop()
# Products with no stock count get no order: they're listed as "Count stock" instead
plan = plan.merge(counted[["store", "item"]].assign(stock_known=True), on=["store", "item"], how="left")
plan["stock_known"] = plan["stock_known"].eq(True)
unknown = ~plan["stock_known"]
plan.loc[unknown, ["order_cases", "order_units", "order_cost", "at_risk_units", "at_risk_value"]] = 0.0
plan.loc[unknown, "reorder_now"] = False
plan.loc[unknown, "capped"] = False
plan.loc[unknown, ["on_hand", "days_of_cover"]] = np.nan
moves = suggest_transfers(plan)
now = plan[plan["reorder_now"]]
order = plan[plan["order_units"] > 0]
to_count = plan[unknown]
risk = plan[plan["at_risk_units"] > 0]
has_costs = plan["unit_cost"].notna().any()

# ---------------- summary ----------------
st.markdown("---")
info, button = st.columns([3, 1], vertical_alignment="center")
if len(now):
    cost = f", {money(now['order_cost'].sum())}" if has_costs else ""
    info.markdown(f'<p class="summary"><b>{len(now)} of {len(plan)} products need ordering now</b> '
                  f'from {now["supplier"].nunique()} suppliers: {now["order_cases"].sum():,.0f} cases{cost}.</p>',
                  unsafe_allow_html=True)
else:
    info.markdown('<p class="summary ok"><b>Nothing needs ordering today.</b></p>', unsafe_allow_html=True)
if len(risk):
    value = f"{money(risk['at_risk_value'].sum())} of fresh stock" if has_costs else "Fresh stock"
    info.markdown(f'<p class="warn">{value} ({risk["at_risk_units"].sum():,.0f} units) is likely to spoil '
                  f'before it sells. See Spoilage.</p>', unsafe_allow_html=True)
if len(to_count):
    info.markdown(f'<p class="warn">{len(to_count)} of {len(plan)} products have no stock count, so they get no '
                  f'order yet. Upload a stock file or fill in "Edit stock counts" under Orders.</p>',
                  unsafe_allow_html=True)
info.markdown(f'<p class="sub">Sales data up to {df["date"].max():%d %b %Y}'
              f'{" (generated demo data)" if demo else ""}.</p>', unsafe_allow_html=True)


order_date = df["date"].max() + pd.Timedelta(days=1)  # orders are placed the morning after the last sales day
po_prefix = PO_PREFIX if demo else "PO"
po_numbers = {sup: f"{po_prefix}-{order_date:%Y%m%d}-{i:02d}" for i, sup in enumerate(suppliers["supplier"], 1)}


def purchase_order(rows: pd.DataFrame) -> str:
    """Purchase order lines a supplier can read: PO number, date, who it's for and what to deliver where."""
    po = rows.assign(po=rows["supplier"].map(po_numbers), date=f"{order_date:%Y-%m-%d}",
                     buyer=BUSINESS if demo else "")
    return (po[["po", "date", "buyer", "supplier", "store", "item", "order_cases", "case_size", "order_units",
                "unit_cost", "order_cost"]]
            .rename(columns={"po": "PO number", "date": "Order date", "buyer": "Buyer", "supplier": "Supplier",
                             "store": "Deliver to", "item": "Product", "order_cases": "Cases",
                             "case_size": "Units per case", "order_units": "Units", "unit_cost": "Unit cost",
                             "order_cost": "Cost"})
            .to_csv(index=False))


button.download_button("Download all orders", purchase_order(order), f"{po_prefix}_orders_{order_date:%Y%m%d}.csv",
                       type="primary", width="stretch")

tab_orders, tab_spoil, tab_forecast, tab_accuracy, tab_setup = st.tabs(
    ["Orders", f"Spoilage ({len(risk)})", "Forecast", "Accuracy", "Products & suppliers"])

# ---------------- orders, one block per supplier ----------------
with tab_orders:
    first = f"Needs ordering ({len(order)})" if len(order) or not len(to_count) else f"Needs a stock count ({len(to_count)})"
    options = [f"Needs ordering ({len(order)})"] + ([f"Needs a stock count ({len(to_count)})"] if len(to_count) else []) \
        + [f"All products ({len(plan)})"]
    show = st.segmented_control("Show", options, default=first, label_visibility="collapsed") or options[0]
    rows = plan if show.startswith("All") else to_count if show.startswith("Needs a stock") else order
    if rows.empty:
        st.write("Nothing to order right now.")
    colour = {"Order now": f"color:{URGENT};font-weight:600", "Order soon": f"color:{SOON}", "OK": f"color:{GREY}",
              "Count stock": f"color:{SOON};font-style:italic"}

    for sup in suppliers["supplier"]:
        g = rows[rows["supplier"] == sup]
        if g.empty:
            continue
        info_sup = suppliers.set_index("supplier").loc[sup]
        to_order = g[g["order_units"] > 0]
        total = f" · {money(to_order['order_cost'].sum())}" if has_costs else ""
        st.markdown(f'<p class="supplier"><b>{sup}</b> <span>delivers in {day_word(info_sup["lead_time"])}, '
                    f'ordered every {day_word(info_sup["order_every"])} · {len(to_order)} line{"" if len(to_order) == 1 else "s"}, '
                    f'{to_order["order_cases"].sum():,.0f} cases{total}</span></p>', unsafe_allow_html=True)
        view = pd.DataFrame({
            "Status": np.where(~g["stock_known"], "Count stock", np.where(g["reorder_now"], "Order now",
                               np.where(g["order_units"] > 0, "Order soon", "OK"))),
            "Store": g["store"], "Product": g["item"], "In stock": g["on_hand"],
            "Days left": g["days_of_cover"].replace(np.inf, np.nan),
            "Cases": g["order_cases"], "Units": g["order_units"], "Cost": g["order_cost"],
            "Note": np.where(g["capped"], "Limited by shelf life", ""),
        })
        if not has_costs:
            view = view.drop(columns="Cost")
        if not g["capped"].any():
            view = view.drop(columns="Note")
        styled = (view.style
                  .map(lambda v: colour.get(v, ""), subset=["Status"])
                  .map(lambda v: "font-weight:600" if float(v) > 0 else f"color:{LIGHT}", subset=["Cases"])
                  .map(lambda v: f"color:{GREY}", subset=[c for c in ["Note"] if c in view])
                  .format({"In stock": "{:,.0f}", "Days left": "{:.1f}", "Cases": "{:,.0f}", "Units": "{:,.0f}",
                           "Cost": money}, na_rep="–"))
        st.dataframe(styled, hide_index=True, width="stretch", height=full_height(len(view)))
        if len(to_order):
            st.download_button(f"Purchase order {po_numbers[sup]}", purchase_order(to_order),
                               f"{po_numbers[sup]}_{sup.replace(' ', '_').replace('.', '')}.csv", key=f"po_{sup}")

    st.caption("Quantities cover the supplier's delivery time plus the days until the next order, with a safety "
               f"margin for a {service:.0%} chance of not running out, rounded up to whole cases. Fresh products "
               "are limited to what is expected to sell before they go off.")

    with st.expander("Edit stock counts"):
        st.data_editor(st.session_state[f"stock_{data_id}"], hide_index=True, width="stretch", key=stock_key,
                       disabled=["store", "item"], column_config={
                           "store": "Store", "item": "Product",
                           "on_hand": st.column_config.NumberColumn("In stock", min_value=0, step=1, format="%d")})

# ---------------- spoilage ----------------
with tab_spoil:
    if risk.empty:
        st.write("No fresh stock is expected to spoil. Stock levels match what will sell.")
    else:
        view = pd.DataFrame({
            "Store": risk["store"], "Product": risk["item"], "In stock": risk["on_hand"],
            "Shelf life": risk["shelf_life"], "Sells before it goes off": risk["sells_in_shelf_life"],
            "Likely to spoil": risk["at_risk_units"], "Value at cost": risk["at_risk_value"],
        }).sort_values("Value at cost", ascending=False)
        if not has_costs:
            view = view.drop(columns="Value at cost")
        st.dataframe(view.style.format({"In stock": "{:,.0f}", "Shelf life": "{:.0f} days",
                                        "Sells before it goes off": "{:,.0f}", "Likely to spoil": "{:,.0f}",
                                        "Value at cost": money}, na_rep="–")
                     .map(lambda v: f"color:{SOON};font-weight:600", subset=["Likely to spoil"]),
                     hide_index=True, width="stretch", height=full_height(len(view)))

        if len(moves):
            st.markdown("**Move stock between stores instead of ordering more**")
            for m in moves.itertuples():
                st.markdown(f"- Move **{m.units:,.0f} {m.item}** from {m.from_store} to {m.to_store}")
        st.caption("Other options: mark these products down, or skip the next order. This assumes today's stock "
                   "is fresh, so the real risk may be higher.")

# ---------------- forecast chart ----------------
with tab_forecast:
    a, b, _ = st.columns([1, 1, 2])
    store = a.selectbox("Store", sorted(df["store"].unique()))
    item = b.selectbox("Product", items)
    hist = df[(df["store"] == store) & (df["item"] == item) & (df["date"] > df["date"].max() - pd.Timedelta(days=70))]
    fc = forecast[(forecast["store"] == store) & (forecast["item"] == item)]
    std = model.residual_std.query("store == @store and item == @item")["residual_std"]
    band = z_score(service) * (float(std.iloc[0]) if len(std) else 0.0)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pd.concat([fc["date"], fc["date"][::-1]]),
                             y=pd.concat([fc["forecast"] + band, (fc["forecast"] - band).clip(lower=0)[::-1]]),
                             fill="toself", fillcolor="rgba(17,17,17,0.07)", line=dict(width=0),
                             name="Range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hist["date"], y=hist["sales"], name="Sold", line=dict(color=LIGHT, width=1.5)))
    fig.add_trace(go.Scatter(x=fc["date"], y=fc["forecast"], name="Forecast", line=dict(color=INK, width=2.5)))
    fig.add_vline(x=df["date"].max(), line=dict(color=LIGHT, dash="dot", width=1))
    fig.add_annotation(x=hist["date"].iloc[len(hist) // 2], y=1, yref="paper", text="Sold", showarrow=False,
                       font=dict(color=GREY), yanchor="top")
    fig.add_annotation(x=fc["date"].iloc[len(fc) // 2], y=1, yref="paper", text="Forecast", showarrow=False,
                       font=dict(color=INK), yanchor="top")
    st.plotly_chart(chart_layout(fig, 380), width="stretch", config={"displayModeBar": False})

    price = products.set_index("item")["price"].get(item, np.nan)
    revenue = f", about {money(fc['forecast'].sum() * price)} in sales" if pd.notna(price) else ""
    st.caption(f"Units per day. The shaded band is the range sales should fall in {service:.0%} of the time. "
               f"Next {horizon} days: about {fc['forecast'].sum():,.0f} units{revenue}.")

# ---------------- accuracy ----------------
with tab_accuracy:
    scores = bt["scores"]
    names = {"LightGBM": "ShelfCast", "Seasonal naive": "Same as last week", "28-day average": "28-day average"}
    ml, naive = scores["LightGBM"]["WAPE"], scores["Seasonal naive"]["WAPE"]
    st.markdown(f"Trained on sales up to {bt['cutoff']:%d %b %Y}, then tested on the next {horizon} days, which "
                f"the model had not seen. Its forecasts were off by **{ml:.1%}** of units sold, against "
                f"{naive:.1%} for simply repeating last week's sales.")

    table = pd.DataFrame({names[k]: v for k, v in scores.items()}).T
    table.index.name = "Method"
    st.dataframe(table.reset_index().style.format({"WAPE": "{:.1%}", "Bias": "{:+.1%}", "RMSLE": "{:.3f}"})
                 .map(lambda v: "font-weight:600" if v == "ShelfCast" else "", subset=["Method"]),
                 hide_index=True, width="stretch")
    st.caption("WAPE: total error as a share of units sold. Bias: above zero means the forecast was too high "
               "overall. RMSLE: the Kaggle competition metric. Lower is better for WAPE and RMSLE.")

    st.markdown("**What the forecast relies on most**")
    imp = bt["importance"].head(8)
    imp = (imp / bt["importance_total"]).rename(index=nice_feature)[::-1]
    bars = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=INK,
                            hovertemplate="%{y}: %{x:.0%}<extra></extra>"))
    bars.update_xaxes(tickformat=".0%")
    st.plotly_chart(chart_layout(bars, 280), width="stretch", config={"displayModeBar": False})

# ---------------- products & suppliers ----------------
with tab_setup:
    st.markdown("**Suppliers**")
    st.data_editor(st.session_state[f"suppliers_{data_id}"], hide_index=True, width="stretch", key=suppliers_key,
                   disabled=["supplier"], column_config={
                       "supplier": "Supplier",
                       "lead_time": st.column_config.NumberColumn("Delivery time (days)", min_value=1, max_value=14,
                                                                  step=1),
                       "order_every": st.column_config.NumberColumn("Order every (days)", min_value=1,
                                                                    max_value=14, step=1)})
    st.markdown("**Products**")
    st.data_editor(st.session_state[f"products_{data_id}"], hide_index=True, width="stretch", key=products_key,
                   disabled=["item"], column_config={
                       "item": "Product", "category": "Category",
                       "supplier": st.column_config.SelectboxColumn("Supplier", options=list(suppliers["supplier"]),
                                                                    required=True),
                       "unit_cost": st.column_config.NumberColumn("Unit cost", min_value=0, format="$%.2f"),
                       "price": st.column_config.NumberColumn("Shelf price", min_value=0, format="$%.2f"),
                       "case_size": st.column_config.NumberColumn("Units per case", min_value=1, step=1),
                       "shelf_life": st.column_config.NumberColumn("Shelf life (days)", min_value=1, step=1,
                                                                   help="Leave empty if it doesn't spoil.")})
    st.caption("Changes apply straight away to the orders and spoilage check. Delivery time plus order "
               "frequency above 14 days makes the app forecast 28 days ahead.")
