# ShelfCast: demand forecasting and purchase orders for grocery stores

Forecasts how much of each product every store will sell over the next two weeks, then turns that into
supplier-ready purchase orders: whole cases, costed, and capped so fresh food isn't ordered faster than it sells.

Built with LightGBM, pandas and Streamlit. Kaggle public leaderboard: **RMSLE 0.406**.

![ShelfCast app](docs/app.png)
*The app running for "Corner Basket Grocers", a fictional 3-store demo client.*

## The problem
Small grocery chains usually reorder by gut feeling or by copying last week's numbers. That leads to:
- **Stock-outs**: lost sales and customers who shop elsewhere.
- **Overstock**: cash stuck on shelves and, for bread, dairy and produce, food thrown away.

ShelfCast learns each product's demand pattern (weekday rhythm, paydays, promotions, holidays, trend,
seasonality) and recommends **what to order, from which supplier, how much and when**, for an in-stock
target the owner chooses.

## Results
Trained on Kaggle's [Store Sales – Favorita](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
data (54 stores × 33 product families, 1,782 daily series), then scored on the **final 14 days, which the
model never saw** (2–15 Aug 2017):

| Model | RMSLE ↓ | WAPE ↓ | Bias |
|---|---|---|---|
| Seasonal naive (repeat last week) | 0.601 | 23.2% | +9.5% |
| 28-day average | 0.504 | 21.6% | +3.7% |
| **ShelfCast (LightGBM)** | **0.402** | **14.1%** | +3.5% |

**39% less forecast error than repeating last week's sales.**

*WAPE = total absolute error ÷ total sales: "on average we're off by X% of volume". A slight positive bias
suits a reorder tool, since a small overstock costs less than empty shelves.*

![Holdout forecast](reports/figures/holdout_forecast.png)
![Feature importance](reports/figures/feature_importance.png)

### Kaggle submissions
Each change was tested on its own (an ablation) before keeping it:

| Submission | Public RMSLE |
|---|---|
| One model for all 16 days, zero rule | 0.427 |
| One model per day ahead + holidays, no zero rule | 0.436 |
| **One model per day ahead + holidays + zero rule** | **0.406** |

The backtest said the zero rule (forecast 0 for products a store hasn't sold in 8 weeks) slightly hurt, but
the leaderboard disagreed. The cause: on the first test day, products that had sold nothing for two months
have promotions, the model reacts to them, and RMSLE punishes "forecast 300, sold 0" very heavily. One test
window isn't enough, so holidays were also checked on four windows (better RMSLE in all four).

The full pipeline, with explanations, is in [`notebooks/shelfcast_kaggle.ipynb`](notebooks/shelfcast_kaggle.ipynb).

## What the app does
- **Orders per supplier.** Each supplier has its own delivery time and order schedule (the bakery delivers
  daily, the wholesaler weekly), and gets its own purchase-order CSV.
- **Whole cases, with costs.** Quantities are rounded up to the supplier's case size and priced, per line,
  per supplier and in total.
- **Shelf-life cap.** Fresh products are never ordered beyond what is expected to sell before they go off.
- **Spoilage warnings.** Stock likely to spoil before it sells, with its value at cost.
- **Transfers between stores.** "Move 36 Bread Rolls from Downtown to Riverside" when one store has too much
  and another is about to order.
- **Editable products, suppliers and stock counts**, plus CSV upload with column mapping for your own sales data.

## How it works
```
sales CSV ─► standardize ─► features ─► LightGBM ─► daily forecast ─► reorder policy ─► supplier orders
             (any column    (lags ≥ horizon,  (global model,   (per store    (lead time,       (cases, cost,
              names)         rolling stats,    log1p target)    and product)  safety stock,     shelf-life cap,
                             calendar, promo,                                 service level)    spoilage)
                             holidays)
```
Key design decisions:
- **Direct multi-horizon, leak-free features.** Every sales feature for day *t* only uses data up to
  *t − horizon*, so there is no recursion and no error building up. A unit test checks that no future data
  leaks in. For Kaggle, one model per day ahead lets tomorrow's forecast use yesterday's sales.
- **Known-in-advance inputs.** Promotions and Ecuador's national, regional and local holiday calendar
  describe the day being forecast, which is safe because they're published ahead of time.
- **One global model** across all stores and products, so low-volume products borrow patterns from the rest.
- **log1p target** with L2 loss, which directly optimises RMSLE and handles volumes that differ by 1000×.
- **Honest evaluation:** time-based holdout, early stopping on a separate window, comparison against the
  baselines a shop owner would actually use, and the leaderboard as a final check.
- **From forecast to decision:** safety stock = z(service level) × forecast error × √lead time, using each
  product's own backtest error, so unpredictable products get more buffer.

## Quick start
```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -e ".[app,dev]"

pytest                                   # run the tests
python scripts/train.py --data sample    # train on the demo grocery data
streamlit run app/streamlit_app.py       # open the app
```

### Train on the real Kaggle data
1. Accept the rules on the [competition page](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
   and download the data into `data/raw/` (or use `python scripts/download_data.py` with a Kaggle API token).
2. Run:
```bash
python scripts/train.py --data favorita      # backtest, metrics and charts in reports/
python scripts/make_submission.py            # Kaggle submission.csv (about 20-30 minutes)
```

### Use your own data
Any CSV with daily sales works: `date, store, item, sales[, promo]`. Upload it in the app (you can map your
own column names), or run `python scripts/train.py --data path/to/sales.csv`.

## Project structure
```
src/shelfcast/
  data.py         loading, cleaning, gap-filling into one standard schema
  features.py     leak-free lag, rolling and calendar features
  holidays.py     holiday calendar per store (national, regional, local, moved holidays)
  model.py        LightGBM training, backtest vs. baselines, forecasting
  inventory.py    reorder point, safety stock and order quantity
  catalog.py      supplier schedules, case sizes, costs, shelf-life cap, spoilage, transfers
  metrics.py      RMSLE, WAPE, bias
  sample_data.py  the fictional "Corner Basket Grocers" demo data
scripts/          download_data.py, train.py, make_submission.py
notebooks/        Kaggle notebook (public score 0.406)
app/              Streamlit web app
tests/            unit tests, including the data-leakage test and the ordering rules
```

## Roadmap
- [x] Holiday and event features
- [x] Supplier orders in whole cases, costs, shelf-life cap and spoilage warnings
- [ ] Probabilistic forecasts (quantile regression) in place of the normal-error assumption
- [ ] Multi-window backtesting for every change, not just holidays
- [ ] Apply store-to-store transfers to the orders automatically
- [ ] Integrations with point-of-sale systems (Shopify, Square, Loyverse) for automatic daily updates
