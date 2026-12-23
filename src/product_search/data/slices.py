"""Tag each query by the kind of constraint it contains.

negation : the shopper rules something out ("shirt without stripes", "sugar free candy")
number   : the shopper gives a size or amount ("64gb memory card", "size 10 shoes")
ordinary : neither

The rules were written by reading training queries only.

    python -m product_search.data.slices           # writes data/processed/queries.parquet
    python -m product_search.data.slices --check   # check 100 test queries by hand, y or n
"""

import argparse
import re
from pathlib import Path

import polars as pl

OUT = Path("data/processed")
CHECK_FILE = Path("results/slice_check.csv")

# Phrases that contain a negation word but rule nothing out: titles, slogans, faults, product names
NOT_A_CONSTRAINT = re.compile(
    r"with (or|and|&) without|without (you|me|us|him|her|them|a cause|end|limits?)\b|(live|world|day|life) without"
    r"|\bnot (work|today|enough|only|just|so\b|your|my|guilty|alone|included|found|responsible|for sale|sure|going)"
    r"|\b(or|if|why|how|to|of|i|we|you|they|it|he|she|there) not\b|'(s|re|m|ve) not\b"
    r"|\b(is|are|am|was|were|do|does|did|will|would|can|could|should|shall|may|might|must|has|have) not\b"
    r"|\bnot (a|an|the) (toy|drill|option|joke|game)\b"
)
# "no show socks" and "no touch dispenser" name a product feature, they don't exclude a part
NO_FEATURE = (
    r"no|not|one|more|way|time|longer|matter|is|it|its|go|man|name|fear|limits?|problem|regrets?|worries|other|us|you|we"
    r"|show|slip|touch|rinse|scratch|chew|tip|leak|drill|stick|tears?|heat|sew|spill|bark|pull|dig|iron|bake|cook"
    r"|knead|mess|crush|crease|shock|screw|squeeze|bite|scoot|steam|wash|tie|pill|roll|skid|fly|kink|bend|cut|contact"
)
# Only "free" after something people avoid. "hands free" and "free shipping" don't count.
AVOIDED = (
    r"sugar|gluten|fat|dairy|lactose|milk|egg|nut|peanut|soy|grain|wheat|corn|yeast|meat|carb|salt|sodium|msg|caffeine"
    r"|alcohol|nicotine|thc|latex|powder|bpa|bpas|phthalate|paraben|sulfate|silicone|oil|aluminum|fluoride|fragrance"
    r"|scent|perfume|dye|color|chemical|ammonia|acetone|bleach|preservative|toxin|lead|nickel|metal|plastic|pvc"
    r"|formaldehyde|talc|gelatin|allergen|acid|ad|wire|lint|dust|odor"
)
CUES = {
    "without": re.compile(r"\b(?:without|w/o)\s+(?P<excluded>\S.*)"),
    "not": re.compile(r"\bnot\s+(?P<excluded>\S.*)"),
    "no": re.compile(rf"(?:^|\s)no\s+(?!(?:{NO_FEATURE})\b|\d)(?P<excluded>[a-z].*)"),
    "free": re.compile(rf"\b(?P<excluded>{AVOIDED})s?[ -]free\b"),
}

UNIT = (
    r"gb|tb|mb|mm|cm|m|in|inch|inches|ft|foot|feet|yd|yards?|oz|ounces?|lbs?|pounds?|kg|g|mg|ml|l|liters?|cc"
    r"|qt|quarts?|gal|gallons?|cups?|w|watts?|v|volts?|mah|amps?|hz|hp|psi|btu|awg|gauge|grit|lumens?"
    r"|packs?|pk|count|ct|pcs?|pieces?|ply|mp|k|years?|yr|months?|watt"
)
NUMBER = re.compile(
    rf"(?<![a-z0-9])\d+(?:[./]\d+)?\s?-?(?:{UNIT})\b"  # 64gb, 2.5 inch, 1/2 hp
    r"|(?<![a-z0-9])\d+(?:\.\d+)?\s?x\s?\d+"  # 8 x 10
    r"|(?<![a-z0-9])\d+(?:[./]\d+)?\s?(?:\"|''|”|“)"  # 10"
    r"|\bsize\s?\d+"  # size 10
)


def negation(query: str) -> tuple[str | None, str | None]:
    """(cue, excluded words) such as ("without", "stripes"), or (None, None)."""
    q = query.lower().replace("’", "'")
    if NOT_A_CONSTRAINT.search(q):
        return None, None
    for cue, pattern in CUES.items():
        found = pattern.search(q)
        if found:
            return cue, found["excluded"].strip()
    return None, None


def has_number(query: str) -> bool:
    return NUMBER.search(query.lower()) is not None


def build() -> pl.DataFrame:
    pairs = pl.read_parquet(OUT / "pairs.parquet")
    queries = pairs.select("query_id", "query", "fold").unique().sort("query_id")
    tags = [negation(q) for q in queries["query"]]
    return queries.with_columns(
        pl.Series("cue", [t[0] for t in tags], dtype=pl.String),
        pl.Series("excluded", [t[1] for t in tags], dtype=pl.String),
        pl.Series("number", [has_number(q) for q in queries["query"]]),
        pl.col("query").str.split(" ").list.len().alias("n_words"),
    ).with_columns(pl.col("cue").is_not_null().alias("negation"))


def check(queries: pl.DataFrame) -> None:
    """Show 100 test queries one by one and save each answer. Quit with q, run again to continue."""
    test = queries.filter(pl.col("fold") == "test")
    sample = pl.concat(
        [
            test.filter(pl.col("cue") == "without")
            .sample(40, seed=0)
            .with_columns(tag=pl.lit("without")),
            test.filter(pl.col("cue") == "not")
            .sample(40, seed=0)
            .with_columns(tag=pl.lit("not")),
            test.filter(pl.col("number") & ~pl.col("negation"))
            .sample(20, seed=0)
            .with_columns(tag=pl.lit("number")),
        ]
    )
    answers = {}
    if CHECK_FILE.exists():
        answers = dict(
            pl.read_csv(CHECK_FILE).select("query_id", "correct").iter_rows()
        )

    for i, row in enumerate(sample.iter_rows(named=True), 1):
        if row["query_id"] in answers:
            continue
        question = (
            "gives a size or amount?"
            if row["tag"] == "number"
            else f"rules out: {row['excluded']}?"
        )
        print(f"\n[{i}/100]  {row['query']}\n          {question}")
        answer = ""
        while answer not in ("y", "n", "q"):
            answer = input("          y / n / q: ").strip().lower()
        if answer == "q":
            break
        answers[row["query_id"]] = answer
        done = sample.filter(pl.col("query_id").is_in(list(answers)))
        done = done.with_columns(
            pl.col("query_id")
            .replace_strict(answers, return_dtype=pl.String)
            .alias("correct")
        )
        CHECK_FILE.parent.mkdir(exist_ok=True)
        done.select("query_id", "tag", "query", "correct").write_csv(CHECK_FILE)

    if answers:
        done = pl.read_csv(CHECK_FILE)
        print()
        for tag in ("without", "not", "number"):
            part = done.filter(pl.col("tag") == tag)
            print(f"{tag:<8} {(part['correct'] == 'y').sum()} of {part.height} correct")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    queries = build()
    queries.write_parquet(OUT / "queries.parquet")
    for fold in ("train", "val", "test"):
        part = queries.filter(pl.col("fold") == fold)
        cues = "  ".join(f"{cue}: {(part['cue'] == cue).sum()}" for cue in CUES)
        ordinary = part.filter(~pl.col("negation") & ~pl.col("number")).height
        print(
            f"{fold:<5}  negation: {part['negation'].sum()} ({cues})  number: {part['number'].sum()}  ordinary: {ordinary}"
        )

    if args.check:
        check(queries)


if __name__ == "__main__":
    main()
