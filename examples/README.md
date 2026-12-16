# Example files: a complete test shop

`pt_grocery/` holds the demo client, PT Grocery Store, as the four CSV files the app accepts under
**Upload CSV**. The sales are generated (see `src/shelfcast/sample_data.py`), not real store data.
Regenerate them with:

```
python scripts/make_demo_csvs.py
```

Uploading all four gives exactly the same result as the app's **Demo data** button. Leave files
out to see what happens when a shop has less information.

## 1. `sales.csv`: what sold (required)

One row per **day × store × product**. This is the only file the model learns from.

| Column | Meaning | Example |
|---|---|---|
| `date` | The sales day, `YYYY-MM-DD` | `2026-11-30` |
| `store` | Store name | `Downtown` |
| `item` | Product name, spelled the same every day | `Milk 1L` |
| `sales` | Units sold that day (0 if none) | `82` |
| `promo` | Optional. `1` if the product was on promotion that day, else `0` | `0` |

The example covers 730 days (1 Dec 2024 to 30 Nov 2026), 3 stores (Downtown, Riverside,
Hillcrest) and 15 products: 32,850 rows. The generated sales follow weekly rhythm, paydays, seasons,
promotions about 8% of the time, and a slow trend, so the model has real patterns to find.

Your own file can use different column names: the app asks which column is which. It needs at
least about 100 days of history.

## 2. `stock.csv`: what's on the shelf now (optional)

One row per **store × product**: the count at the end of the last sales day.

| Column | Meaning | Example |
|---|---|---|
| `store`, `item` | Must match the names in `sales.csv` | `Downtown`, `Bananas (kg)` |
| `on_hand` | Units in stock right now | `635` |

**Without this file there is no order.** Sales say what left the shelf, not what's still on it, so
products with no count are listed as **Count stock** and get no order until you upload a count or
type it under **Orders → Edit stock counts**. The app never invents stock for uploaded data.

## 3. `products.csv`: how each product is bought (optional)

One row per product.

| Column | Meaning | Example |
|---|---|---|
| `item` | Product name, as in `sales.csv` | `White Bread` |
| `category` | For grouping | `Bakery` |
| `supplier` | Who you buy it from; must match `suppliers.csv` | `Sunrise Bakery` |
| `unit_cost` | What you pay per unit | `0.85` |
| `price` | What you sell it for | `1.69` |
| `case_size` | Units per case; orders are rounded up to whole cases | `10` |
| `shelf_life` | Days before it goes off; empty if it keeps | `3` |

Without it, every product gets cases of 1, no cost, no shelf life and the supplier "Main supplier".
Orders still work, but with no costs and no spoilage warnings.

## 4. `suppliers.csv`: when deliveries come (optional)

| Column | Meaning | Example |
|---|---|---|
| `supplier` | Supplier name | `Central Wholesale` |
| `lead_time` | Days from ordering to delivery | `3` |
| `order_every` | Days between orders (1 = daily, 7 = weekly) | `7` |

An order covers `lead_time + order_every` days of forecast sales, plus a safety margin. Without
this file, suppliers default to 2-day delivery, ordered weekly.

## Things to try

- **All four files:** the full result: orders per supplier, costs, spoilage and transfers.
- **`sales.csv` only:** the forecast and accuracy work, but every product says *Count stock*.
- **Sales + stock:** real orders, but no costs or spoilage warnings.
- **Edit `stock.csv`:** set a product's `on_hand` to `0` and it jumps to *Order now*; set it very
  high and a fresh product shows up under *Spoilage*.
- **Change a supplier's `lead_time`** from 1 to 3 and its orders grow to cover the longer wait.
