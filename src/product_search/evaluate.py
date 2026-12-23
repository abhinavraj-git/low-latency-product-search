"""Score a ranker on the judged products of each query, overall and per query type.

python -m product_search.evaluate random --fold test
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from product_search import runlog
from product_search.metrics import bootstrap_ci, ndcg_per_query

DATA = Path("data/processed")
PER_QUERY = Path("data/per_query")  # kept for paired tests between two runs
SLICES = ["all", "ordinary", "negation", "number"]
METRICS = {"ndcg": None, "ndcg@10": 10}


def load_pairs(fold: str) -> pl.DataFrame:
    return pl.read_parquet(DATA / "pairs.parquet").filter(pl.col("fold") == fold)


def evaluate(run: str, fold: str, pairs: pl.DataFrame, scores) -> pl.DataFrame:
    """`scores` holds one number per row of `pairs`, higher meaning more relevant."""
    assert len(scores) == pairs.height, "need one score per pair"
    values = {}
    for metric, k in METRICS.items():
        ids, values[metric] = ndcg_per_query(
            pairs["query_id"], scores, pairs["gain"], k
        )
    per_query = pl.DataFrame({"query_id": ids, **values})

    tags = pl.read_parquet(DATA / "queries.parquet").select("query_id", *SLICES[1:])
    per_query = per_query.join(
        tags, on="query_id", how="left", validate="1:1"
    ).with_columns(all=pl.lit(True))
    assert per_query.null_count().sum_horizontal().item() == 0, "a query has no tags"

    rows = []
    for name in SLICES:
        part = per_query.filter(name)
        for metric in METRICS:
            low, high = bootstrap_ci(part[metric])
            result = {"value": part[metric].mean(), "low": low, "high": high}
            result = {key: round(number, 4) for key, number in result.items()}
            rows.append(
                {
                    "run": run,
                    "fold": fold,
                    "slice": name,
                    "metric": metric,
                    **result,
                    "n": part.height,
                }
            )
    runlog.log(rows)
    PER_QUERY.mkdir(parents=True, exist_ok=True)
    per_query.write_parquet(PER_QUERY / f"{run}_{fold}.parquet")

    print(f"\n{run} on {fold}  (commit {runlog.current_commit()})")
    print(
        f"{'slice':<10}{'queries':>8}{'nDCG':>9}{'nDCG@10':>10}   95% interval of nDCG@10"
    )
    for full, top in zip(rows[::2], rows[1::2]):
        print(
            f"{full['slice']:<10}{full['n']:>8}{full['value']:>9.3f}{top['value']:>10.3f}   {top['low']:.3f} to {top['high']:.3f}"
        )
    return per_query


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=["random"])
    parser.add_argument("--fold", choices=["val", "test"], default="val")
    args = parser.parse_args()

    pairs = load_pairs(args.fold)
    # Equal scores share their average gain, which is exactly what random ordering gives on average
    evaluate(args.run, args.fold, pairs, np.zeros(pairs.height))


if __name__ == "__main__":
    main()
