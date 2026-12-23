"""Score a ranker on the pair benchmark.

Each item has two queries and two products. Query A should prefer product A, query B product B:
    "always maxi pads without wings"  ->  pads without wings
    "always maxi pads with wings"     ->  pads with wings
An item counts only if both queries are right, so guessing scores 25%.

    python -m product_search.bench.pairs    # check the file, then score BM25
"""

from pathlib import Path
from typing import Callable

import numpy as np
import polars as pl

from product_search import runlog
from product_search.metrics import bootstrap_ci

PAIRS = Path("benchmark/pilot_pairs.csv")
TYPES = ["negation", "number", "control"]


def item_scores(aa, ab, ba, bb) -> np.ndarray:
    """1 if both queries prefer their own product. A tie counts as half, like a coin flip.

    `ab` is the score of query A with product B, and so on.
    """

    def wins(right, wrong):
        right, wrong = np.asarray(right, dtype=float), np.asarray(wrong, dtype=float)
        return (right > wrong) + 0.5 * (right == wrong)

    return wins(aa, ab) * wins(bb, ba)


def evaluate_pairs(
    run: str, score: Callable[[list[str], list[str]], np.ndarray], path: Path = PAIRS
) -> pl.DataFrame:
    """`score(queries, texts)` returns one number per (query, text), higher meaning a better match."""
    pairs = pl.read_csv(path)
    qa, qb = pairs["query_a"].to_list(), pairs["query_b"].to_list()
    ta, tb = pairs["text_a"].to_list(), pairs["text_b"].to_list()
    values = np.asarray(score(qa + qa + qb + qb, ta + tb + ta + tb), dtype=float)
    aa, ab, ba, bb = np.split(values, 4)
    pairs = pairs.with_columns(pl.Series("correct", item_scores(aa, ab, ba, bb)))

    rows = []
    print(f"\n{run} on {path.stem}: both queries right (guessing = 25%)")
    for kind in TYPES:
        correct = pairs.filter(pl.col("type") == kind)["correct"].to_numpy()
        low, high = bootstrap_ci(correct)
        print(
            f"{kind:<10}{len(correct):>4} items {correct.mean():>7.0%}   {low:.0%} to {high:.0%}"
        )
        result = {
            "value": round(correct.mean(), 4),
            "low": round(low, 4),
            "high": round(high, 4),
            "n": len(correct),
        }
        rows.append(
            {
                "run": run,
                "fold": path.stem,
                "slice": kind,
                "metric": "pair_accuracy",
                **result,
            }
        )
    runlog.log(rows)
    return pairs


def check(path: Path = PAIRS) -> None:
    """No product may appear in our training data, and every text must match the catalogue."""
    pairs = pl.read_csv(path)
    products = pl.read_parquet(
        "data/processed/products.parquet", columns=["product_id", "text", "in_train"]
    )
    for side in ("a", "b"):
        joined = pairs.join(
            products, left_on=f"product_{side}", right_on="product_id", how="left"
        )
        assert joined["in_train"].null_count() == 0, "unknown product"
        assert not joined["in_train"].any(), (
            "a benchmark product appears in the training data"
        )
        assert (joined[f"text_{side}"] == joined["text"]).all(), (
            "a text differs from the catalogue"
        )
    counts = {kind: (pairs["type"] == kind).sum() for kind in TYPES}
    print(f"{path}: {pairs.height} items {counts}, no training products")


def main() -> None:
    from product_search.retrieval.bm25 import BM25

    check()
    texts = pl.read_parquet("data/processed/products.parquet", columns=["text"])[
        "text"
    ].to_list()
    row = {text: i for i, text in enumerate(texts)}
    bm25 = BM25(texts)
    evaluate_pairs(
        "bm25",
        lambda queries, docs: np.array(
            [bm25.scores(q)[row[d]] for q, d in zip(queries, docs)]
        ),
    )


if __name__ == "__main__":
    main()
