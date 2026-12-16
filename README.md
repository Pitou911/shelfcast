# ShelfCast: demand forecasting and purchase orders for grocery stores

Forecasts how much of each product every store will sell over the next two weeks, then turns that into
supplier-ready purchase orders: whole cases, costed, and capped so fresh food isn't ordered faster than it sells.

Built with LightGBM, FastAPI and Streamlit. Kaggle public leaderboard: **RMSLE 0.406**.
**[Live store app](https://pt-grocery-shelfcast.streamlit.app)** · **[API docs](https://shelfcast-api.onrender.com/docs)** · **[Case study](https://pitou911.github.io/shelfcast/showcase/)** · **[Kaggle notebook](https://www.kaggle.com/code/kiritou/shelfcast-per-day-lightgbm-holidays-0-406)**
*(Free hosting: the first visit after a quiet spell takes about a minute while the servers wake up.)*

Three parts:
1. **Model**: leak-free features and LightGBM, measured honestly against simple baselines.
2. **Public API** (FastAPI): any business trains a model on its own sales history, then asks for forecasts and orders.
3. **Store app** (Streamlit): the daily ordering screen for a demo client, PT Grocery Store, running on the API.

![PT Grocery Store app](docs/app.png)
*The ordering screen for PT Grocery Store, a demo client (its sales history is generated).*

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

The full pipeline, with explanations, is in [`notebooks/shelfcast_kaggle.ipynb`](notebooks/shelfcast_kaggle.ipynb), and runs publicly on Kaggle: [ShelfCast: per-day LightGBM + holidays](https://www.kaggle.com/code/kiritou/shelfcast-per-day-lightgbm-holidays-0-406).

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

## The API
```bash
pip install -e ".[api]"
uvicorn shelfcast.api:app --reload        # interactive docs at http://localhost:8000/docs
```

| Endpoint | What it does |
|---|---|
| `POST /v1/models` | Train on your sales history (`date, store, item, sales[, promo]`); returns a `model_id` and an honest backtest |
| `POST /v1/models/{id}/forecast` | Daily forecast per store and product, with each product's typical error |
| `POST /v1/models/{id}/orders` | Stock, products and suppliers in; orders in whole cases with costs, spoilage and transfers out |
| `DELETE /v1/models/{id}` | Delete the model and its data straight away (otherwise after 24 hours) |
| `GET /v1/demo` | A ready-made example business to try the endpoints with |

Because it's free and public it protects itself: an upload size limit, a per-IP rate limit, at most two
trainings at a time, and a cap on models kept in memory. From Python, use the client:
```python
from shelfcast.client import ShelfCastClient
api = ShelfCastClient("http://localhost:8000")
info = api.train(sales)                                   # a DataFrame
plan, transfers, summary = api.orders(info["model_id"], stock, products, suppliers)
```
To run the store app on the API instead of a local model, set `SHELFCAST_API_URL` before starting it.

### Deploying for free
- **API → Render** (free web service, from this repo): build command `pip install ".[api]"`, start command
  `uvicorn shelfcast.api:app --host 0.0.0.0 --port $PORT`, environment variables `PYTHON_VERSION=3.12.7`,
  `SHELFCAST_TRAINING_SLOTS=1`, `SHELFCAST_MAX_ROWS=100000` (the free plan has 512 MB of memory).
  Live at [shelfcast-api.onrender.com](https://shelfcast-api.onrender.com/docs). `deploy/huggingface/` has a Dockerfile for container hosts.
- **Store app → Streamlit Community Cloud:** deploy `app/streamlit_app.py` from this repo with the secret
  `SHELFCAST_API_URL = "https://shelfcast-api.onrender.com"`. Live at [pt-grocery-shelfcast.streamlit.app](https://pt-grocery-shelfcast.streamlit.app).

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

Add a stock count (`store, item, on_hand`) to get orders: the app never invents stock for uploaded data.
Product details (case size, cost, shelf life) and supplier delivery times are optional extra files.
[`examples/pt_grocery/`](examples/) has all four files for a complete test shop, with each column explained
in [`examples/README.md`](examples/README.md).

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
  api.py          the public FastAPI service
  client.py       Python client for the API (used by the store app)
  sample_data.py  the PT Grocery Store demo client: products, suppliers, generated sales
scripts/          download_data.py, train.py, make_submission.py
notebooks/        Kaggle notebook (public score 0.406)
app/              Streamlit store app and PT Grocery Store logo
deploy/           Dockerfile for hosting the API in a container
docs/showcase/    case study page
tests/            unit tests (data leakage, ordering rules) and end-to-end API tests
```

## Roadmap
- [x] Holiday and event features
- [x] Supplier orders in whole cases, costs, shelf-life cap and spoilage warnings
- [x] Public API with a Python client
- [ ] Probabilistic forecasts (quantile regression) in place of the normal-error assumption
- [ ] Multi-window backtesting for every change, not just holidays
- [ ] Apply store-to-store transfers to the orders automatically
- [ ] Integrations with point-of-sale systems (Shopify, Square, Loyverse) for automatic daily updates
