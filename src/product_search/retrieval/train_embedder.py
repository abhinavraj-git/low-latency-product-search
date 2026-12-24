"""Fine-tune the embedding model on real shopping queries.

Each example is a query, an Exact product and a product judged not Exact for the same query.
The model learns to put the query closer to the Exact one than to that product and to every
other product in the batch. The best epoch on val is saved. Test queries are never used here.

    python -m product_search.retrieval.train_embedder --limit 640 --epochs 1 --batch 32    # quick check
    python -m product_search.retrieval.train_embedder                                      # full run on a GPU
"""

import argparse

import polars as pl
import torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.evaluation import SentenceEvaluator
from sentence_transformers.sentence_transformer.losses import (
    CachedMultipleNegativesRankingLoss,
)

from product_search.evaluate import DATA, load_pairs
from product_search.metrics import ndcg_per_query
from product_search.retrieval.encode import INSTRUCTION, MAX_TOKENS, MODEL

SEED = 42
PER_QUERY = (
    8  # at most this many Exact products per query, so long lists do not dominate
)


def with_text(pairs: pl.DataFrame) -> pl.DataFrame:
    products = pl.read_parquet(
        DATA / "products.parquet", columns=["product_id", "text"]
    )
    return pairs.join(products, on="product_id", how="left", maintain_order="left")


def make_examples(pairs: pl.DataFrame) -> pl.DataFrame:
    """One row per Exact product, with a random not-Exact product of the same query."""
    pairs = pairs.sample(fraction=1.0, shuffle=True, seed=SEED)
    exact = pairs.filter(pl.col("label") == "E").with_columns(
        n=pl.int_range(pl.len()).over("query_id")
    )
    exact = exact.filter(pl.col("n") < PER_QUERY)
    others = pairs.filter(pl.col("label") != "E").with_columns(
        n=pl.int_range(pl.len()).over("query_id"), size=pl.len().over("query_id")
    )
    sizes = others.select("query_id", "size").unique()
    # Go round the not-Exact products again if a query has fewer of them than Exact ones
    exact = exact.join(sizes, on="query_id").with_columns(
        n=pl.col("n") % pl.col("size")
    )
    examples = exact.join(others, on=["query_id", "n"], suffix="_other")
    examples = examples.filter(
        pl.col("text") != pl.col("text_other")
    )  # a few listings are exact copies
    return examples.select(
        anchor=INSTRUCTION + pl.col("query"), positive="text", negative="text_other"
    ).sample(fraction=1.0, shuffle=True, seed=SEED)


class ValNDCG(SentenceEvaluator):
    """nDCG@10 on the judged products of the val queries."""

    def __init__(self, pairs: pl.DataFrame):
        super().__init__()
        self.primary_metric = "val_ndcg@10"
        self.pairs = pairs
        self.queries = pairs["query"].unique(maintain_order=True).to_list()
        self.texts = pairs["text"].unique(maintain_order=True).to_list()

    def __call__(self, model, output_path=None, epoch=-1, steps=-1) -> dict[str, float]:
        def encode(texts):
            return model.encode(
                texts, batch_size=128, normalize_embeddings=True, convert_to_tensor=True
            )

        query_row = {text: row for row, text in enumerate(self.queries)}
        text_row = {text: row for row, text in enumerate(self.texts)}
        queries = encode([INSTRUCTION + q for q in self.queries])[
            [query_row[q] for q in self.pairs["query"]]
        ]
        products = encode(self.texts)[[text_row[t] for t in self.pairs["text"]]]
        scores = (queries * products).sum(dim=1).float().cpu().numpy()
        value = float(
            ndcg_per_query(self.pairs["query_id"], scores, self.pairs["gain"], 10)[
                1
            ].mean()
        )
        print(f"\nepoch {max(epoch, 0):.0f}: nDCG@10 on val = {value:.4f}", flush=True)
        return {self.primary_metric: value}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", default="checkpoints/bge-small-esci")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--rate", type=float, default=3e-5)
    parser.add_argument(
        "--limit", type=int, help="train on this many examples, for a quick check"
    )
    args = parser.parse_args()

    examples = make_examples(with_text(load_pairs("train")))
    val = with_text(load_pairs("val"))
    if args.limit:
        examples = examples.head(args.limit)
        val = val.filter(
            pl.col("query_id").is_in(
                val["query_id"].unique().sort().head(100).implode()
            )
        )
    print(
        f"{examples.height} training examples, {val['query_id'].n_unique()} val queries"
    )
    print(examples.row(0, named=True))

    model = SentenceTransformer(args.model)
    model.max_seq_length = MAX_TOKENS
    evaluator = ValNDCG(val)
    evaluator(model)  # the score before training

    settings = SentenceTransformerTrainingArguments(
        output_dir=args.out + "-steps",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        learning_rate=args.rate,
        warmup_steps=args.epochs * examples.height // args.batch // 10,
        fp16=torch.cuda.is_available(),
        batch_sampler="no_duplicates",  # the same query twice in a batch would count its own Exact products as wrong
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=evaluator.primary_metric,
        logging_steps=100,
        report_to="none",
        seed=SEED,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=settings,
        train_dataset=Dataset.from_polars(examples),
        # Same result as the full batch, but it goes through the GPU 64 examples at a time
        loss=CachedMultipleNegativesRankingLoss(model, mini_batch_size=64),
        evaluator=evaluator,
    )
    trainer.train()
    model.save_pretrained(args.out)
    print(f"saved the best epoch to {args.out}")


if __name__ == "__main__":
    main()
