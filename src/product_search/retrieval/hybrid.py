"""Hybrid search: keyword search and meaning search together.

Their scores are on different scales, so only the positions are combined (reciprocal rank fusion):
a product gets weight / (K + position) from each list, and the two are added.

    python -m product_search.retrieval.hybrid --tune         # try 12 settings on val
    python -m product_search.retrieval.hybrid --fold test    # score the chosen setting
"""

import argparse
import csv
from pathlib import Path

import faiss
import numpy as np
import polars as pl

from product_search.evaluate import DATA, evaluate, load_pairs
from product_search.metrics import ndcg_per_query, recall_at_k
from product_search.retrieval.bm25 import BM25, score_pairs
from product_search.retrieval.dense import EMBEDDINGS, load_vectors
from product_search.retrieval.hnsw import EF
from product_search.retrieval.recall import evaluate_recall

DEPTH = 200  # products taken from each search
K, WORDS = 60, 0.75  # weight of keyword search (meaning search has 1), chosen with --tune
GRID = [(k, words) for k in (10, 30, 60) for words in (0.5, 0.75, 1.0, 1.5)]
TUNING = Path("results/hybrid_tuning.csv")


def fuse(
    by_words: np.ndarray, by_meaning: np.ndarray, k: int = K, words: float = WORDS
) -> np.ndarray:
    """Merge two lists of product rows, best first."""
    points: dict[int, float] = {}
    for weight, rows in ((words, by_words), (1.0, by_meaning)):
        for position, row in enumerate(rows.tolist(), start=1):
            points[row] = points.get(row, 0.0) + weight / (k + position)
    return np.array(sorted(points, key=points.get, reverse=True))


def fuse_pairs(pairs: pl.DataFrame, k: int = K, words: float = WORDS) -> np.ndarray:
    """The same formula inside each query's judged products. Equal scores share a position."""
    position = lambda name: (
        pl.col(name).rank("average", descending=True).over("query_id")
    )
    return (
        pairs.select(words / (k + position("bm25")) + 1 / (k + position("dense")))
        .to_series()
        .to_numpy()
    )


def search_both(name: str, fold: str):
    """Judged pairs with both scores, and the top rows of each search for every query."""
    products = pl.read_parquet(
        DATA / "products.parquet", columns=["product_id", "text"]
    )
    ids = products["product_id"].to_list()
    row_of = {product_id: row for row, product_id in enumerate(ids)}
    pairs = load_pairs(fold)
    pairs = pairs.with_columns(row=pl.Series([row_of[p] for p in pairs["product_id"]]))

    vectors, queries, query_row = load_vectors(name, ids)
    pair_queries = queries[[query_row[q] for q in pairs["query_id"]]]
    dense_scores = (pair_queries * vectors[pairs["row"].to_numpy()]).sum(axis=1)
    del vectors, pair_queries  # the index holds its own copy

    index = faiss.read_index(str(EMBEDDINGS / name / "hnsw.index"))
    index.hnsw.efSearch = EF
    query_ids = pairs["query_id"].unique().to_list()
    _, found = index.search(queries[[query_row[q] for q in query_ids]], DEPTH)
    by_meaning = dict(zip(query_ids, found))
    del index

    bm25_scores, by_words = score_pairs(BM25(products["text"].to_list()), pairs, DEPTH)
    pairs = pairs.with_columns(
        bm25=pl.Series(bm25_scores), dense=pl.Series(dense_scores)
    )
    return pairs, by_words, by_meaning, np.array(ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="bge-small", help="folder of the vectors")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--fold", choices=["val", "test"], default="val")
    args = parser.parse_args()

    fold = "val" if args.tune else args.fold
    pairs, by_words, by_meaning, ids = search_both(args.name, fold)

    if args.tune:
        exact = dict(
            pairs.filter(pl.col("label") == "E")
            .group_by("query_id")
            .agg("row")
            .iter_rows()
        )
        recall = lambda search: np.mean(
            [recall_at_k(search(q).tolist(), exact[q], 100) for q in exact]
        )
        ndcg = lambda scores: ndcg_per_query(
            pairs["query_id"], scores, pairs["gain"], 10
        )[1].mean()
        print(
            f"words only     recall@100={recall(by_words.get):.4f}   nDCG@10={ndcg(pairs['bm25'].to_numpy()):.4f}"
        )
        print(
            f"meaning only   recall@100={recall(by_meaning.get):.4f}   nDCG@10={ndcg(pairs['dense'].to_numpy()):.4f}"
        )
        results = []
        for k, words in GRID:
            row = {
                "k": k,
                "words": words,
                "recall@100": recall(
                    lambda q: fuse(by_words[q], by_meaning[q], k, words)
                ),
                "ndcg@10": ndcg(fuse_pairs(pairs, k, words)),
            }
            results.append({key: round(float(value), 4) for key, value in row.items()})
            print(
                f"k={k:<3} words={words:<5} recall@100={row['recall@100']:.4f}   nDCG@10={row['ndcg@10']:.4f}"
            )
        with TUNING.open("w", newline="") as f:
            writer = csv.DictWriter(f, results[0])
            writer.writeheader()
            writer.writerows(results)
        best = max(results, key=lambda r: r["recall@100"])
        print(
            f"best recall: k={best['k']:.0f} words={best['words']}   the code uses k={K} words={WORDS}"
        )
        return

    run = f"hybrid-{args.name}"
    evaluate(run, fold, pairs, fuse_pairs(pairs))
    evaluate_recall(
        run,
        fold,
        pairs,
        {q: ids[fuse(by_words[q], by_meaning[q])].tolist() for q in by_words},
    )


if __name__ == "__main__":
    main()
