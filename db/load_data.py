"""
Load the Olist CSVs into Postgres.

Run from the project root:
    uv run python db/load_data.py

To load into Neon instead of local Docker (PowerShell):
    $env:ENV_FILE=".env.neon"
    uv run python db/load_data.py

Safe to re-run: it empties all tables first, then reloads everything
in a single transaction (all or nothing).
"""

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# ---------- Paths and connection ----------

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
ENV_FILE = os.getenv("ENV_FILE", ".env")
load_dotenv(ROOT / ENV_FILE)

url = URL.create(
    drivername="postgresql+psycopg",
    username=os.environ["POSTGRES_USER"],
    password=os.environ["POSTGRES_PASSWORD"],
    host=os.getenv("POSTGRES_HOST", "localhost"),
    port=int(os.getenv("POSTGRES_PORT", "5432")),
    database=os.environ["POSTGRES_DB"],
)
SSLMODE = os.getenv("POSTGRES_SSLMODE", "").strip()
engine = create_engine(url, connect_args={"sslmode": SSLMODE} if SSLMODE else {})
print(f"Using {ENV_FILE} -> host {url.host}")

# Parent tables first (foreign-key order)
TABLE_ORDER = [
    "category_translation",
    "customers",
    "sellers",
    "geolocation",
    "products",
    "orders",
    "order_items",
    "payments",
    "reviews",
]


def read_csv(filename: str) -> pd.DataFrame:
    """Read a CSV, keeping zip-code prefixes as text (leading zeros)."""
    path = RAW / filename
    cols = pd.read_csv(path, nrows=0).columns
    dtypes = {c: str for c in cols if "zip_code_prefix" in c}
    return pd.read_csv(path, dtype=dtypes)


def to_ts(df: pd.DataFrame, cols: list[str]) -> None:
    for c in cols:
        df[c] = pd.to_datetime(df[c], errors="raise")


def to_date(df: pd.DataFrame, cols: list[str]) -> None:
    for c in cols:
        df[c] = pd.to_datetime(df[c], errors="raise").dt.date


def most_common(df: pd.DataFrame, key: str, col: str) -> pd.DataFrame:
    """Most frequent value of `col` for each `key`."""
    return (
        df.groupby([key, col]).size().reset_index(name="n")
        .sort_values([key, "n"], ascending=[True, False])
        .drop_duplicates(key)[[key, col]]
    )


# ---------- Build each clean table ----------

def build_category_translation() -> pd.DataFrame:
    df = read_csv("product_category_name_translation.csv")
    missing = pd.DataFrame({
        "product_category_name": [
            "pc_gamer",
            "portateis_cozinha_e_preparadores_de_alimentos",
        ],
        "product_category_name_english": [
            "pc_gamer",
            "portable_kitchen_and_food_preparers",
        ],
    })
    return pd.concat([df, missing], ignore_index=True)


def build_customers() -> pd.DataFrame:
    return read_csv("olist_customers_dataset.csv")


def build_sellers() -> pd.DataFrame:
    return read_csv("olist_sellers_dataset.csv")


def build_geolocation() -> pd.DataFrame:
    df = read_csv("olist_geolocation_dataset.csv").drop_duplicates()

    # Drop points outside Brazil's bounding box (known bad coordinates)
    in_brazil = df["geolocation_lat"].between(-34, 6) & df["geolocation_lng"].between(-74, -34)
    df = df[in_brazil]

    key = "geolocation_zip_code_prefix"
    coords = df.groupby(key, as_index=False)[["geolocation_lat", "geolocation_lng"]].mean()
    city = most_common(df, key, "geolocation_city")
    state = most_common(df, key, "geolocation_state")

    out = coords.merge(city, on=key).merge(state, on=key)
    return out.rename(columns={
        key: "zip_code_prefix",
        "geolocation_lat": "latitude",
        "geolocation_lng": "longitude",
        "geolocation_city": "city",
        "geolocation_state": "state",
    })


def build_products() -> pd.DataFrame:
    df = read_csv("olist_products_dataset.csv").rename(columns={
        "product_name_lenght": "product_name_length",
        "product_description_lenght": "product_description_length",
    })
    int_cols = [
        "product_name_length", "product_description_length", "product_photos_qty",
        "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm",
    ]
    df[int_cols] = df[int_cols].round().astype("Int64")
    return df


def build_orders() -> pd.DataFrame:
    df = read_csv("olist_orders_dataset.csv")
    to_ts(df, [
        "order_purchase_timestamp", "order_approved_at",
        "order_delivered_carrier_date", "order_delivered_customer_date",
    ])
    to_date(df, ["order_estimated_delivery_date"])
    return df


def build_order_items() -> pd.DataFrame:
    df = read_csv("olist_order_items_dataset.csv")
    to_ts(df, ["shipping_limit_date"])
    df[["price", "freight_value"]] = df[["price", "freight_value"]].round(2)
    return df


def build_payments() -> pd.DataFrame:
    df = read_csv("olist_order_payments_dataset.csv")
    df["payment_value"] = df["payment_value"].round(2)
    return df


def build_reviews() -> pd.DataFrame:
    df = read_csv("olist_order_reviews_dataset.csv")
    to_date(df, ["review_creation_date"])
    to_ts(df, ["review_answer_timestamp"])
    return df


BUILDERS = {
    "category_translation": build_category_translation,
    "customers": build_customers,
    "sellers": build_sellers,
    "geolocation": build_geolocation,
    "products": build_products,
    "orders": build_orders,
    "order_items": build_order_items,
    "payments": build_payments,
    "reviews": build_reviews,
}


# ---------- Load ----------

def main() -> None:
    frames = {}
    for name in TABLE_ORDER:
        frames[name] = BUILDERS[name]()
        print(f"Prepared {name:<22} {len(frames[name]):>9,} rows")

    with engine.begin() as conn:  # one transaction: all or nothing
        conn.execute(text(
            "TRUNCATE " + ", ".join(reversed(TABLE_ORDER)) + " CASCADE"
        ))
        for name in TABLE_ORDER:
            frames[name].to_sql(
                name, conn, if_exists="append", index=False,
                method="multi", chunksize=1000,
            )
            print(f"Loaded   {name}")

    print("\nRow counts in database:")
    with engine.connect() as conn:
        for name in TABLE_ORDER:
            count = conn.execute(text(f"SELECT COUNT(*) FROM {name}")).scalar()
            print(f"  {name:<22} {count:>9,}")


if __name__ == "__main__":
    main()