import numpy as np
import polars as pl

from product_search.bench.pairs import PAIRS, TYPES, item_scores


def test_an_item_needs_both_queries_right():
    #               both right, only A right, both wrong, two ties
    aa, ab = [2, 2, 0, 1], [1, 1, 1, 1]
    ba, bb = [1, 2, 1, 1], [2, 1, 0, 1]
    assert item_scores(aa, ab, ba, bb).tolist() == [1, 0, 0, 0.25]


def test_guessing_scores_a_quarter():
    rng = np.random.default_rng(0)
    assert abs(item_scores(*rng.normal(size=(4, 100_000))).mean() - 0.25) < 0.01


def test_pilot_file_is_well_formed():
    pairs = pl.read_csv(PAIRS)
    assert pairs.height == 100 and set(pairs["type"]) == set(TYPES)
    assert pairs["pair_id"].is_unique().all()
    assert (pairs["product_a"] != pairs["product_b"]).all()
    assert (pairs["query_a"] != pairs["query_b"]).all()
