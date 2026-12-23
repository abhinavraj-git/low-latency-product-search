"""Where do models fail on the "without" pairs?

For each model: how often each query is right on its own, whether it helps when the listing itself
uses the word "without", and which pairs it gets wrong.

    python -m product_search.bench.failures
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch

from product_search.bench.pairs import PAIRS
from product_search.bench.ready_made import RERANKERS, reranker_scores

OUT = Path("results/pilot_failures.csv")


def query_results(pairs: pl.DataFrame, score) -> tuple[np.ndarray, np.ndarray]:
    """For each pair: did the "without" query pick the right product, and did the "with" query?"""
    qa, qb = pairs["query_a"].to_list(), pairs["query_b"].to_list()
    ta, tb = pairs["text_a"].to_list(), pairs["text_b"].to_list()
    aa, ab, ba, bb = np.split(
        np.asarray(score(qa + qa + qb + qb, ta + tb + ta + tb), dtype=float), 4
    )
    return aa > ab, bb > ba


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "models", nargs="*", metavar="model", help=f"any of: {', '.join(RERANKERS)}"
    )
    models = parser.parse_args().models or ["ms-marco-L6", "bge-reranker-v2-m3"]

    pairs = pl.read_csv(PAIRS).filter(pl.col("type") == "negation")
    says_without = (
        pairs["text_a"].str.to_lowercase().str.contains(r"\bwithout\b").to_numpy()
    )
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"{pairs.height} negation pairs; in {says_without.sum()} the right listing uses the word 'without'\n"
    )
    print(
        f"{'model':<20}{'without query':>14}{'with query':>12}{'both':>7}   both, listing says without / says it another way"
    )
    table = pairs.select("pair_id", "query_a").with_columns(
        pl.Series("says_without", says_without)
    )
    for name in models:
        without_ok, with_ok = query_results(
            pairs, reranker_scores(RERANKERS[name], device)
        )
        both = without_ok & with_ok
        print(
            f"{name:<20}{without_ok.mean():>14.0%}{with_ok.mean():>12.0%}{both.mean():>7.0%}"
            f"   {both[says_without].mean():.0%} / {both[~says_without].mean():.0%}"
        )
        table = table.with_columns(
            pl.Series(f"{name} without", without_ok), pl.Series(f"{name} with", with_ok)
        )
    table.write_csv(OUT)

    first = models[0]
    wrong = table.filter(~pl.col(f"{first} without") | ~pl.col(f"{first} with"))
    print(f"\n{first} gets these {wrong.height} wrong:")
    for row in wrong.iter_rows(named=True):
        missed = [side for side in ("without", "with") if not row[f"{first} {side}"]]
        print(f"  {row['query_a']:<48} wrong on: {' and '.join(missed)}")


if __name__ == "__main__":
    main()
