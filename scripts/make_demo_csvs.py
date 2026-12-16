"""Write the PT Grocery Store demo as CSV files you can upload in the app (Upload CSV).

    python scripts/make_demo_csvs.py

Creates examples/pt_grocery/ with sales.csv, stock.csv, products.csv and suppliers.csv.
See examples/README.md for what each file contains.
"""
from pathlib import Path

from shelfcast.sample_data import make_sample_sales, sample_products, sample_stock, sample_suppliers

OUT = Path(__file__).resolve().parents[1] / "examples" / "pt_grocery"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sales = make_sample_sales()
    files = {
        "sales.csv": sales.assign(sales=sales["sales"].astype(int), promo=sales["promo"].astype(int)),
        "stock.csv": sample_stock(sales).assign(on_hand=lambda d: d["on_hand"].astype(int)),
        "products.csv": sample_products().assign(shelf_life=lambda d: d["shelf_life"].astype("Int64")),
        "suppliers.csv": sample_suppliers(),
    }
    for name, df in files.items():
        df.to_csv(OUT / name, index=False, date_format="%Y-%m-%d")
        print(f"{name:14s} {len(df):>6,} rows  ({(OUT / name).stat().st_size / 1024:,.0f} KB)")


if __name__ == "__main__":
    main()
