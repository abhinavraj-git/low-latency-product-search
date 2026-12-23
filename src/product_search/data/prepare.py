"""Turn the raw ESCI files into two clean tables.

data/processed/products.parquet : one row per US product (our search catalogue)
data/processed/pairs.parquet    : one row per judged query-product pair, with its fold

    python -m product_search.data.prepare
"""

from pathlib import Path

import numpy as np
import polars as pl

RAW = Path("data/raw")
OUT = Path("data/processed")

# Gains used in the KDD Cup 2022 ranking task
GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
VAL_FRACTION = 0.10
SEED = 42


def clean(column: str) -> pl.Expr:
    """Collapse whitespace and turn empty strings into nulls."""
    text = pl.col(column).str.replace_all(r"\s+", " ").str.strip_chars()
    return pl.when(text.str.len_chars() > 0).then(text)


def load_pairs() -> pl.DataFrame:
    """US queries from the reduced version, the one used for ranking."""
    return (
        pl.scan_parquet(RAW / "examples.parquet")
        .filter((pl.col("small_version") == 1) & (pl.col("product_locale") == "us"))
        .select(
            "query_id",
            clean("query").alias("query"),
            "product_id",
            pl.col("esci_label").alias("label"),
            pl.col("esci_label")
            .replace_strict(GAINS, return_dtype=pl.Float64)
            .alias("gain"),
            "split",
        )
        .collect()
    )


def add_fold(pairs: pl.DataFrame) -> pl.DataFrame:
    """Split by query, never by row. The official test split stays untouched."""
    train_ids = np.sort(
        pairs.filter(pl.col("split") == "train")["query_id"].unique().to_numpy()
    )
    n_val = round(len(train_ids) * VAL_FRACTION)
    val_ids = np.random.default_rng(SEED).permutation(train_ids)[:n_val]
    fold = (
        pl.when(pl.col("split") == "test")
        .then(pl.lit("test"))
        .when(pl.col("query_id").is_in(val_ids.tolist()))
        .then(pl.lit("val"))
        .otherwise(pl.lit("train"))
    )
    return pairs.with_columns(fold.alias("fold")).drop("split")


def load_products(pairs: pl.DataFrame) -> pl.DataFrame:
    """Every judged US product, with one text field: title | brand | color | bullet points."""
    # in_train marks products seen in training queries, so the benchmark can avoid them
    ids = pairs.group_by("product_id").agg(
        (pl.col("fold") != "test").any().alias("in_train")
    )
    return (
        pl.scan_parquet(RAW / "products.parquet")
        .filter(pl.col("product_locale") == "us")
        .select(
            "product_id",
            clean("product_title").alias("title"),
            clean("product_brand").alias("brand"),
            clean("product_color").alias("color"),
            clean("product_bullet_point").str.slice(0, 300).alias("bullets"),
        )
        .join(ids.lazy(), on="product_id", how="inner")
        .with_columns(
            pl.concat_str(
                "title", "brand", "color", "bullets", separator=" | ", ignore_nulls=True
            ).alias("text")
        )
        .select("product_id", "title", "brand", "text", "in_train")
        .sort("product_id")
        .collect(engine="streaming")
    )


def main() -> None:
    pairs = add_fold(load_pairs())
    products = load_products(pairs)

    # Checks: stop here rather than build on broken data
    assert (
        pairs.group_by("query_id").agg(pl.col("fold").n_unique())["fold"].max() == 1
    ), "a query is in two folds"
    assert products["product_id"].is_unique().all(), "duplicate products"
    assert products.height == pairs["product_id"].n_unique(), (
        "some judged products were not found"
    )
    assert products["text"].str.len_chars().min() > 0, "a product has no text"

    OUT.mkdir(parents=True, exist_ok=True)
    pairs.write_parquet(OUT / "pairs.parquet")
    products.write_parquet(OUT / "products.parquet")

    print(
        f"products: {products.height:,}  (only in test: {(~products['in_train']).sum():,})"
    )
    for fold in ("train", "val", "test"):
        part = pairs.filter(pl.col("fold") == fold)
        print(
            f"{fold:<5}  queries: {part['query_id'].n_unique():>6,}  pairs: {part.height:>7,}"
        )
    print("example:", products["text"][0][:150])


if __name__ == "__main__":
    main()
