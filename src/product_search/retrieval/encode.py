"""Turn every product and every query into a vector with an embedding model.

Products are encoded once, ahead of time. At search time only the query needs encoding.
The full run is meant for a Kaggle GPU; --limit gives a quick check on any machine.

    python -m product_search.retrieval.encode --limit 2000    # quick check, saves nothing
    python -m product_search.retrieval.encode                 # everything
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sentence_transformers import SentenceTransformer

DATA = Path("data/processed")
OUT = Path("data/embeddings")
MODEL = "BAAI/bge-small-en-v1.5"
INSTRUCTION = "Represent this sentence for searching relevant passages: "  # bge wants this on queries only
MAX_TOKENS = 256


def catalogue_id(product_ids: list[str]) -> str:
    """Short fingerprint of the catalogue order, so vectors are never matched to the wrong products."""
    return hashlib.sha256("\n".join(product_ids).encode()).hexdigest()[:12]


def load_model(path: str) -> SentenceTransformer:
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    # Half precision is about twice as fast on a GPU
    kwargs = {} if device == "cpu" else {"dtype": torch.float16}
    model = SentenceTransformer(path, device=device, model_kwargs=kwargs)
    model.max_seq_length = MAX_TOKENS
    return model


def encode(
    model: SentenceTransformer, texts: list[str], batch_size: int = 128
) -> np.ndarray:
    vectors = model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True
    )
    assert np.isfinite(vectors).all(), "a vector contains NaN or infinity"
    return vectors.astype(
        np.float16
    )  # a quarter of the size of float64, and accurate enough


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default=MODEL, help="Hugging Face name or a local folder"
    )
    parser.add_argument(
        "--name", default="bge-small", help="folder name for the vectors"
    )
    parser.add_argument(
        "--limit", type=int, help="only encode this many products, and save nothing"
    )
    args = parser.parse_args()

    products = pl.read_parquet(
        DATA / "products.parquet", columns=["product_id", "text"]
    )
    queries = (
        pl.read_parquet(DATA / "pairs.parquet", columns=["query_id", "query"])
        .unique()
        .sort("query_id")
    )
    model = load_model(args.model)

    if args.limit:
        sample = products.sample(args.limit, seed=0)["text"].to_list()
        encode(model, sample[:256])  # warm-up
        start = time.time()
        encode(model, sample)
        speed = args.limit / (time.time() - start)
        print(
            f"{speed:.0f} products per second on {model.device}: about {products.height / speed / 60:.0f} min for all"
        )
        return

    folder = OUT / args.name
    folder.mkdir(parents=True, exist_ok=True)
    start = time.time()
    np.save(
        folder / "queries.npy",
        encode(model, [INSTRUCTION + q for q in queries["query"]]),
    )
    np.save(folder / "products.npy", encode(model, products["text"].to_list()))
    info = {
        "model": args.model,
        "products": products.height,
        "queries": queries.height,
        "catalogue": catalogue_id(products["product_id"].to_list()),
        "minutes": round((time.time() - start) / 60, 1),
    }
    (folder / "info.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main()
