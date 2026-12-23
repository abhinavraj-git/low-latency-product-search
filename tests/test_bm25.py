import numpy as np
import polars as pl

from product_search.retrieval.bm25 import BM25, score_pairs, top

CATALOGUE = [
    "red running shoes",
    "blue cotton shirt",
    "striped cotton shirt",
    "usb cable",
    "running shorts",
]


def test_matching_products_come_first():
    scores = BM25(CATALOGUE).scores(
        "Cotton Shirts"
    )  # different case and plural still match
    assert set(top(scores, 2)) == {1, 2}
    assert scores[3] == 0


def test_query_with_no_known_word_scores_zero():
    assert np.all(BM25(CATALOGUE).scores("zzz") == 0)


def test_pair_scores_line_up_with_their_rows():
    bm25 = BM25(CATALOGUE)
    pairs = pl.DataFrame(
        {
            "query_id": [9, 4, 9],
            "query": ["usb cable", "running", "usb cable"],
            "row": [3, 0, 0],
        }
    )
    scores, retrieved = score_pairs(bm25, pairs, k=2)
    assert scores[0] == bm25.scores("usb cable")[3] > 0
    assert scores[1] == bm25.scores("running")[0] > 0
    assert scores[2] == 0
    assert retrieved[9][0] == 3
