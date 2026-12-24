"""Fast vector search with an HNSW index.

HNSW links every product to its near neighbours. A search walks along those links, so it looks
at a few thousand products instead of all of them. ef is how widely it looks: higher is slower
but misses less.

    python -m product_search.retrieval.hnsw --build    # build and save the index
    python -m product_search.retrieval.hnsw --tune     # speed and accuracy of each ef, on val
"""

import argparse
import csv
import time
from pathlib import Path

import faiss
import numpy as np
import polars as pl

from product_search.evaluate import DATA, load_pairs
from product_search.retrieval.dense import EMBEDDINGS, exact_search, load_vectors

LINKS = 32  # links per product
EF_BUILD = 200  # how widely to look for good links while building
EF = 800  # chosen with --tune, see results/hnsw_tuning.csv
EF_GRID = (100, 200, 400, 800)
TUNING = Path("results/hnsw_tuning.csv")


def build(products: np.ndarray) -> faiss.IndexHNSWFlat:
    index = faiss.IndexHNSWFlat(products.shape[1], LINKS, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = EF_BUILD
    index.add(products)
    return index


def overlap(found: np.ndarray, exact: np.ndarray) -> float:
    """Share of the true nearest products that the fast search also found."""
    return float(
        np.mean([len(np.intersect1d(a, b)) / len(b) for a, b in zip(found, exact)])
    )


def timed_search(
    index, queries: np.ndarray, k: int, ef: int
) -> tuple[np.ndarray, np.ndarray]:
    """Results and milliseconds per query, one query at a time on one thread, as a live server would."""
    index.hnsw.efSearch = ef
    faiss.omp_set_num_threads(1)
    found, times = [], []
    for query in queries:
        start = time.perf_counter()
        _, rows = index.search(query[None], k)
        times.append(1000 * (time.perf_counter() - start))
        found.append(rows[0])
    return np.stack(found), np.array(times)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="bge-small", help="folder of the vectors")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--tune", action="store_true")
    args = parser.parse_args()

    ids = pl.read_parquet(DATA / "products.parquet", columns=["product_id"])[
        "product_id"
    ].to_list()
    products, queries, query_row = load_vectors(args.name, ids)
    path = EMBEDDINGS / args.name / "hnsw.index"

    if args.build:
        start = time.time()
        index = build(products)
        faiss.write_index(index, str(path))
        print(
            f"{index.ntotal} products, {path.stat().st_size / 1e9:.2f} GB, {(time.time() - start) / 60:.1f} min"
        )

    if args.tune:
        queries = queries[
            [query_row[q] for q in load_pairs("val")["query_id"].unique()]
        ]
        exact = exact_search(products, queries)
        del products  # the index holds its own copy
        index = faiss.read_index(str(path))
        timed_search(index, queries[:200], 100, EF_GRID[0])  # warm-up
        results = []
        for ef in EF_GRID:
            found, times = timed_search(index, queries, 100, ef)
            row = {
                "ef": ef,
                "kept": overlap(found, exact),
                "p50_ms": np.median(times),
                "p99_ms": np.quantile(times, 0.99),
            }
            results.append({key: round(float(value), 4) for key, value in row.items()})
            print(
                f"ef={ef:<4} keeps {row['kept']:.1%} of the exact top 100   p50 {row['p50_ms']:.1f} ms   p99 {row['p99_ms']:.1f} ms"
            )
        with TUNING.open("w", newline="") as f:
            writer = csv.DictWriter(f, results[0])
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
