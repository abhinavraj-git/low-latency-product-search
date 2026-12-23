import numpy as np
import pytest

from product_search.metrics import (
    bootstrap_ci,
    ndcg_per_query,
    paired_test,
    recall_at_k,
)

GAINS = np.array([1.0, 0.1, 0.01, 0.0])


def random_data(n_queries=200, seed=0):
    rng = np.random.default_rng(seed)
    q = np.repeat(np.arange(n_queries), rng.integers(5, 40, n_queries))
    return q, rng.normal(size=len(q)), rng.choice(GAINS, len(q))


def test_perfect_ranking_scores_exactly_one():
    q, _, g = random_data()
    for k in (None, 10):
        _, v = ndcg_per_query(q, g, g, k)
        assert np.allclose(v, 1.0)


def test_value_worked_out_by_hand():
    # Ranked gains 0.1, 1.0. DCG = 0.1 + 1/log2(3). Ideal = 1 + 0.1/log2(3).
    _, v = ndcg_per_query([7, 7], [2.0, 1.0], [0.1, 1.0])
    assert v[0] == pytest.approx((0.1 + 1 / np.log2(3)) / (1 + 0.1 / np.log2(3)))


def test_matches_a_slow_simple_version():
    q, s, g = random_data()
    for k in (None, 10):
        ids, v = ndcg_per_query(q, s, g, k)
        for query, value in zip(ids, v):
            m = q == query
            ranked = g[m][np.argsort(-s[m])][:k]
            ideal = np.sort(g[m])[::-1][:k]
            d = 1 / np.log2(np.arange(2, len(ranked) + 2))
            assert value == pytest.approx((ranked * d).sum() / (ideal * d).sum())


def test_row_order_never_matters_even_with_ties():
    q, s, g = random_data()
    s = np.round(s)  # creates many equal scores
    p = np.random.default_rng(1).permutation(len(q))
    for k in (None, 10):
        _, a = ndcg_per_query(q, s, g, k)
        _, b = ndcg_per_query(q[p], s[p], g[p], k)
        assert np.allclose(a, b)


def test_all_scores_equal_gives_the_random_ranking_average():
    g = np.array([1.0, 0.0, 0.1, 0.0, 1.0])
    _, tied = ndcg_per_query(np.zeros(5), np.zeros(5), g, 3)
    rng = np.random.default_rng(0)
    shuffled = [
        ndcg_per_query(np.zeros(5), rng.permutation(5), g, 3)[1][0] for _ in range(5000)
    ]
    assert tied[0] == pytest.approx(np.mean(shuffled), abs=0.01)


def test_edge_cases():
    assert ndcg_per_query([1, 1], [1.0, 2.0], [0.0, 0.0])[1][0] == 0.0
    with pytest.raises(ValueError):
        ndcg_per_query([1, 1], [1.0, np.nan], [1.0, 0.0])


def test_recall():
    assert recall_at_k(["a", "b", "c"], ["a", "c", "z"], 2) == pytest.approx(1 / 3)
    assert recall_at_k(["a", "b", "c"], ["a", "c"], 3) == 1.0


def test_paired_test_and_interval():
    rng = np.random.default_rng(0)
    before = rng.uniform(size=500)
    change, p = paired_test(before, before + 0.02 + rng.normal(0, 0.05, 500), n=1000)
    assert change == pytest.approx(0.02, abs=0.01) and p < 0.01
    _, p_noise = paired_test(before, before + rng.normal(0, 0.05, 500), n=1000)
    assert p_noise > 0.05
    low, high = bootstrap_ci(before)
    assert low < before.mean() < high
