"""BM25 keyword search over the whole catalogue.

k1 controls how much repeated words count, b how much long texts are penalised.
Both are tuned on validation queries, so later models are compared with a strong baseline.

    python -m product_search.retrieval.bm25 --tune         # try 12 settings on val
    python -m product_search.retrieval.bm25 --fold test    # score the chosen setting
"""

import argparse
import csv
from pathlib import Path

import bm25s
import numpy as np
import polars as pl
import Stemmer

from product_search.evaluate import DATA, evaluate, load_pairs
from product_search.metrics import ndcg_per_query
from product_search.retrieval.recall import evaluate_recall

K1, B = 0.4, 1.0  # chosen with --tune, see results/bm25_tuning.csv
GRID = [(k1, b) for k1 in (0.2, 0.4, 0.8, 1.2) for b in (0.5, 0.75, 1.0)]
TUNING = Path("results/bm25_tuning.csv")


class BM25:
    def __init__(self, texts: list[str], k1: float = K1, b: float = B, tokens=None):
        self.stemmer = Stemmer.Stemmer("english")
        self.size = len(texts)
        self.tokens = tokens or bm25s.tokenize(
            texts, stopwords="en", stemmer=self.stemmer, show_progress=False
        )
        self.index = bm25s.BM25(k1=k1, b=b)
        self.index.index(self.tokens, show_progress=False)

    def scores(self, query: str) -> np.ndarray:
        """One score per product in the catalogue."""
        words = bm25s.tokenize(
            [query],
            stopwords="en",
            stemmer=self.stemmer,
            show_progress=False,
            return_ids=False,
        )[0]
        return (
            self.index.get_scores(words)
            if words
            else np.zeros(self.size, dtype=np.float32)
        )


def top(scores: np.ndarray, k: int) -> np.ndarray:
    """Positions of the k highest scores, best first."""
    best = np.argpartition(-scores, k)[:k]
    return best[np.argsort(-scores[best], kind="stable")]


def score_pairs(
    bm25: BM25, pairs: pl.DataFrame, k: int = 100
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Scores of the judged pairs, plus the top k catalogue rows of every query."""
    pair_scores = np.zeros(pairs.height)
    retrieved = {}
    pairs = pairs.with_row_index("position")
    for (query_id, query), group in pairs.group_by(
        ["query_id", "query"], maintain_order=True
    ):
        scores = bm25.scores(query)
        pair_scores[group["position"].to_numpy()] = scores[group["row"].to_numpy()]
        retrieved[query_id] = top(scores, k)
    return pair_scores, retrieved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--fold", choices=["val", "test"], default="val")
    args = parser.parse_args()

    products = pl.read_parquet(
        DATA / "products.parquet", columns=["product_id", "text"]
    ).with_row_index("row")
    texts = products["text"].to_list()
    fold = "val" if args.tune else args.fold
    pairs = load_pairs(fold).join(
        products.select("product_id", "row"),
        on="product_id",
        how="left",
        maintain_order="left",
    )

    if args.tune:
        tokens, results = None, []
        for k1, b in GRID:
            bm25 = BM25(texts, k1, b, tokens)
            tokens = bm25.tokens
            pair_scores, _ = score_pairs(bm25, pairs)
            value = ndcg_per_query(pairs["query_id"], pair_scores, pairs["gain"], 10)[
                1
            ].mean()
            results.append({"k1": k1, "b": b, "ndcg@10": round(float(value), 5)})
            print(f"k1={k1:<4} b={b:<5} nDCG@10={value:.5f}", flush=True)
        TUNING.parent.mkdir(exist_ok=True)
        with TUNING.open("w", newline="") as f:
            writer = csv.DictWriter(f, ["k1", "b", "ndcg@10"])
            writer.writeheader()
            writer.writerows(results)
        best = max(results, key=lambda r: r["ndcg@10"])
        print(f"best: k1={best['k1']} b={best['b']}   the code uses k1={K1} b={B}")
        return

    pair_scores, retrieved = score_pairs(BM25(texts), pairs)
    evaluate("bm25", fold, pairs, pair_scores)
    ids = products["product_id"].to_numpy()
    evaluate_recall(
        "bm25", fold, pairs, {q: ids[rows].tolist() for q, rows in retrieved.items()}
    )


if __name__ == "__main__":
    main()
