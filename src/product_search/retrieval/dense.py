"""Search by meaning: the products whose vectors are closest to the query vector.

This version compares the query with every product. It is slow but exact, so it shows
the best result the vectors can give. The fast index is judged against it later.

This file must not import torch: torch and faiss can crash when loaded together on a Mac.

    python -m product_search.retrieval.dense --fold test
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from product_search.evaluate import DATA, evaluate, load_pairs
from product_search.retrieval.bm25 import top
from product_search.retrieval.recall import evaluate_recall

EMBEDDINGS = Path("data/embeddings")


def catalogue_id(product_ids: list[str]) -> str:
    """Short fingerprint of the catalogue order, so vectors are never matched to the wrong products."""
    return hashlib.sha256("\n".join(product_ids).encode()).hexdigest()[:12]


def load_vectors(
    name: str, product_ids: list[str]
) -> tuple[np.ndarray, np.ndarray, dict[int, int]]:
    """Product vectors, query vectors, and the row of each query id."""
    folder = EMBEDDINGS / name
    info = json.loads((folder / "info.json").read_text())
    assert info["catalogue"] == catalogue_id(product_ids), (
        "these vectors belong to a different catalogue"
    )
    # encode.py saved the queries sorted by id
    query_ids = (
        pl.read_parquet(DATA / "pairs.parquet", columns=["query_id"])["query_id"]
        .unique()
        .sort()
    )
    products = np.load(folder / "products.npy").astype(np.float32)
    queries = np.load(folder / "queries.npy").astype(np.float32)
    assert len(products) == len(product_ids) and len(queries) == len(query_ids)
    return products, queries, {query_id: row for row, query_id in enumerate(query_ids)}


def exact_search(
    products: np.ndarray, queries: np.ndarray, k: int = 100, batch: int = 64
) -> np.ndarray:
    """The k closest product rows for every query, best first."""
    found = [
        top(scores, k)
        for start in range(0, len(queries), batch)
        for scores in queries[start : start + batch] @ products.T
    ]
    return np.stack(found)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="bge-small", help="folder of the vectors")
    parser.add_argument("--fold", choices=["val", "test"], default="val")
    args = parser.parse_args()

    ids = pl.read_parquet(DATA / "products.parquet", columns=["product_id"])[
        "product_id"
    ]
    products, queries, query_row = load_vectors(args.name, ids.to_list())
    pairs = load_pairs(args.fold)

    # The vectors have length 1, so the dot product is the cosine similarity
    row_of = {product_id: row for row, product_id in enumerate(ids)}
    pair_queries = queries[[query_row[q] for q in pairs["query_id"]]]
    pair_products = products[[row_of[p] for p in pairs["product_id"]]]
    evaluate(args.name, args.fold, pairs, (pair_queries * pair_products).sum(axis=1))

    fold_ids = pairs["query_id"].unique().to_list()
    found = exact_search(products, queries[[query_row[q] for q in fold_ids]])
    ids = ids.to_numpy()
    evaluate_recall(
        args.name,
        args.fold,
        pairs,
        {q: ids[rows].tolist() for q, rows in zip(fold_ids, found)},
    )


if __name__ == "__main__":
    main()
