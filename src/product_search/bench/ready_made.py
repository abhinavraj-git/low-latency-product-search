"""Score ready-made models on the pair benchmark, with no training on our side.

The three ms-marco models share the same family and training data and differ mainly in depth
(2, 6 and 12 layers), so they give a first look at what shrinking a ranker does.

    python -m product_search.bench.ready_made                   # all models
    python -m product_search.bench.ready_made ms-marco-L2       # just one
"""

import argparse

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from product_search.bench.pairs import evaluate_pairs

# Embedding models turn query and product into separate vectors.
EMBEDDERS = {
    "all-MiniLM-L6": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    "bge-small": (
        "BAAI/bge-small-en-v1.5",
        "Represent this sentence for searching relevant passages: ",
    ),
    "bge-small-esci": (  # ours, from train_embedder
        "checkpoints/bge-small-esci",
        "Represent this sentence for searching relevant passages: ",
    ),
}
# Rerankers read the query and the product together.
RERANKERS = {
    "ms-marco-L2": "cross-encoder/ms-marco-MiniLM-L2-v2",
    "ms-marco-L6": "cross-encoder/ms-marco-MiniLM-L6-v2",
    "ms-marco-L12": "cross-encoder/ms-marco-MiniLM-L12-v2",
    "bge-reranker-base": "BAAI/bge-reranker-base",
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
}


def embedder_scores(path: str, instruction: str, device: str):
    model = SentenceTransformer(path, device=device)

    def score(queries: list[str], texts: list[str]) -> np.ndarray:
        q = model.encode(
            [instruction + query for query in queries], normalize_embeddings=True
        )
        t = model.encode(texts, normalize_embeddings=True)
        return (q * t).sum(axis=1)

    return score


def reranker_scores(path: str, device: str):
    model = CrossEncoder(path, max_length=512, device=device)

    def score(queries: list[str], texts: list[str]) -> np.ndarray:
        # Raw scores: a sigmoid would round very sure answers to the same number
        return model.predict(
            list(zip(queries, texts)), batch_size=16, activation_fn=torch.nn.Identity()
        )

    return score


def main() -> None:
    names = [*EMBEDDERS, *RERANKERS]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "models", nargs="*", metavar="model", help=f"any of: {', '.join(names)}"
    )
    chosen = parser.parse_args().models or names
    unknown = set(chosen) - set(names)
    if unknown:
        parser.error(f"unknown model {unknown}, choose from {names}")

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    for name in chosen:
        if name in EMBEDDERS:
            score = embedder_scores(*EMBEDDERS[name], device)
        else:
            score = reranker_scores(RERANKERS[name], device)
        evaluate_pairs(name, score)


if __name__ == "__main__":
    main()
