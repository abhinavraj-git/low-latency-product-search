import numpy as np

from product_search.retrieval.dense import exact_search
from product_search.retrieval.hnsw import build, overlap, timed_search


def test_fast_search_agrees_with_exact_search():
    rng = np.random.default_rng(0)
    products = rng.normal(size=(2000, 16)).astype(np.float32)
    products /= np.linalg.norm(products, axis=1, keepdims=True)
    queries = products[:20]
    found, times = timed_search(build(products), queries, k=10, ef=200)
    assert found[:, 0].tolist() == list(range(20))
    assert overlap(found, exact_search(products, queries, k=10)) > 0.95
    assert len(times) == 20


def test_overlap_counts_shared_products():
    assert overlap(np.array([[1, 2, 3, 4]]), np.array([[4, 3, 9, 8]])) == 0.5
