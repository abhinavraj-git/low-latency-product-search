import numpy as np
import polars as pl

from product_search.retrieval.hybrid import fuse, fuse_pairs


def test_a_product_in_both_lists_beats_one_in_a_single_list():
    merged = fuse(np.array([1, 7]), np.array([2, 7]), k=60, words=1.0)
    assert merged[0] == 7
    assert sorted(merged) == [1, 2, 7]


def test_zero_weight_leaves_the_meaning_order():
    merged = fuse(np.array([9, 8]), np.array([3, 1, 2]), k=60, words=0.0)
    assert merged[:3].tolist() == [3, 1, 2]


def test_pair_scores_use_the_same_formula_per_query():
    pairs = pl.DataFrame(
        {"query_id": [5, 5, 6], "bm25": [2.0, 1.0, 0.0], "dense": [0.1, 0.9, 0.3]}
    )
    expected = [0.5 / 11 + 1 / 12, 0.5 / 12 + 1 / 11, 0.5 / 11 + 1 / 11]
    assert np.allclose(fuse_pairs(pairs, k=10, words=0.5), expected)
