"""Ranking metrics. Every metric lives in exactly one function.

nDCG uses the ESCI gains (E 1.0, S 0.1, C 0.01, I 0.0), is computed per query, then averaged.
"""

import numpy as np


def ndcg_per_query(query_ids, scores, gains, k=None):
    """nDCG of each query. Returns (sorted unique query ids, one value per query).

    Products with equal scores share their average gain, so the order of rows in the
    file can never change the result. A query with no relevant product scores 0.
    """
    query_ids = np.asarray(query_ids)
    scores = np.asarray(scores, dtype=float)
    gains = np.asarray(gains, dtype=float)
    if np.isnan(scores).any():
        raise ValueError("scores contain NaN")

    unique_ids, query = np.unique(query_ids, return_inverse=True)
    n = len(unique_ids)
    first_row = np.concatenate([[0], np.cumsum(np.bincount(query))[:-1]])

    def dcg(sort_key, average_ties):
        order = np.lexsort((-sort_key, query))
        q, key, g = query[order], sort_key[order], gains[order]
        if average_ties:
            new_group = np.r_[True, (q[1:] != q[:-1]) | (key[1:] != key[:-1])]
            group = np.cumsum(new_group) - 1
            g = (np.bincount(group, weights=g) / np.bincount(group))[group]
        rank = np.arange(len(q)) - first_row[q]  # 0 = top result
        discount = 1.0 / np.log2(rank + 2)
        if k is not None:
            discount[rank >= k] = 0.0
        return np.bincount(q, weights=g * discount, minlength=n)

    ideal = dcg(gains, average_ties=False)
    actual = dcg(scores, average_ties=True)
    return unique_ids, np.divide(actual, ideal, out=np.zeros(n), where=ideal > 0)


def recall_at_k(ranked_ids, relevant_ids, k):
    """Share of the relevant products that appear in the top k results of one query."""
    relevant = set(relevant_ids)
    if not relevant:
        return float("nan")
    return len(relevant & set(ranked_ids[:k])) / len(relevant)


def bootstrap_ci(values, n=1000, seed=0):
    """95% confidence interval of the mean, resampling queries."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def paired_test(before, after, n=10_000, seed=0):
    """Mean change per query and its p-value (paired randomization test).

    If the two systems were equally good, swapping them on any query would change nothing.
    The p-value is how often random swaps give a change at least this large.
    """
    diff = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    observed = diff.mean()
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(n):
        signs = rng.integers(0, 2, len(diff)) * 2 - 1
        extreme += abs((signs * diff).mean()) >= abs(observed) - 1e-12
    return float(observed), float((extreme + 1) / (n + 1))
