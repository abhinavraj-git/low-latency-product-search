"""Score a retriever: how many of the Exact products does it find in the whole catalogue?"""

import numpy as np
import polars as pl

from product_search import runlog
from product_search.evaluate import DATA, SLICES
from product_search.metrics import bootstrap_ci, recall_at_k


def evaluate_recall(
    run: str,
    fold: str,
    pairs: pl.DataFrame,
    retrieved: dict[int, list[str]],
    k: int = 100,
) -> None:
    """`retrieved` maps each query id to its product ids, best first."""
    exact = dict(
        pairs.filter(pl.col("label") == "E")
        .group_by("query_id")
        .agg("product_id")
        .iter_rows()
    )
    recall = pl.DataFrame(
        {
            "query_id": list(exact),
            "recall": [recall_at_k(retrieved[q], exact[q], k) for q in exact],
        }
    )
    tags = pl.read_parquet(DATA / "queries.parquet").select("query_id", *SLICES[1:])
    recall = recall.join(tags, on="query_id", how="left").with_columns(all=pl.lit(True))

    rows = []
    print(
        f"\n{run} on {fold}: share of Exact products found in the top {k} of the whole catalogue"
    )
    for name in SLICES:
        values = recall.filter(name)["recall"].to_numpy()
        low, high = bootstrap_ci(values)
        print(
            f"{name:<10}{len(values):>8}{np.mean(values):>9.3f}   {low:.3f} to {high:.3f}"
        )
        result = {
            "value": round(float(np.mean(values)), 4),
            "low": round(low, 4),
            "high": round(high, 4),
        }
        rows.append(
            {
                "run": run,
                "fold": fold,
                "slice": name,
                "metric": f"recall@{k}",
                **result,
                "n": len(values),
            }
        )
    runlog.log(rows)
