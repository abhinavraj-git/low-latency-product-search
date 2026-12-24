import numpy as np

from product_search.retrieval.dense import catalogue_id, exact_search


def test_exact_search_finds_the_closest_products_in_order():
    rng = np.random.default_rng(0)
    products = rng.normal(size=(500, 16)).astype(np.float32)
    products /= np.linalg.norm(products, axis=1, keepdims=True)
    queries = products[[7, 42, 499]]
    found = exact_search(products, queries, k=10, batch=2)
    assert found[:, 0].tolist() == [7, 42, 499]  # every product is closest to itself
    slow = np.argsort(-(queries @ products.T), axis=1)[:, :10]
    assert (found == slow).all()


def test_fingerprint_changes_when_the_order_changes():
    assert catalogue_id(["a", "b"]) != catalogue_id(["b", "a"])
