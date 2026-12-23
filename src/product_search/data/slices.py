"""Tag each query by the kind of constraint it contains.

negation : the shopper rules something out ("shirt without stripes", "sugar free candy")
number   : the shopper gives a size or amount ("64gb memory card", "size 10 shoes")
ordinary : neither

The rules were written by reading training queries only. Test queries that look like a
negation were then judged one by one (by Claude, an AI model), because slogans and book
titles such as "rebel without a crew" fool any rule. See benchmark/negation_test_labels.csv.

    python -m product_search.data.slices    # writes data/processed/queries.parquet
"""

import re
from pathlib import Path

import polars as pl

OUT = Path("data/processed")
LABELS = Path("benchmark/negation_test_labels.csv")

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
    queries = queries.with_columns(
        pl.Series("cue", [t[0] for t in tags], dtype=pl.String),
        pl.Series("excluded", [t[1] for t in tags], dtype=pl.String),
        pl.Series("number", [has_number(q) for q in queries["query"]]),
        pl.col("query").str.split(" ").list.len().alias("n_words"),
    )

    # Test: use the judged labels. Train and val: trust the rules, except "not", which is too noisy.
    labels = pl.read_csv(LABELS).select("query_id", "is_constraint")
    queries = queries.join(labels, on="query_id", how="left").sort("query_id")
    missing = queries.filter((pl.col("fold") == "test") & pl.col("cue").is_not_null() & pl.col("is_constraint").is_null())
    assert missing.height == 0, f"{missing.height} test queries have no label in {LABELS}"
    by_rule = pl.col("cue").is_in(["without", "no", "free"]).fill_null(False)
    return queries.with_columns(
        pl.when(pl.col("fold") == "test")
        .then(pl.col("is_constraint").fill_null(False))
        .otherwise(by_rule)
        .alias("negation"),
        (pl.col("cue").is_null() & ~pl.col("number")).alias("ordinary"),
    ).drop("is_constraint")


def main() -> None:
    queries = build()
    queries.write_parquet(OUT / "queries.parquet")
    for fold in ("train", "val", "test"):
        part = queries.filter(pl.col("fold") == fold)
        found = part.filter("negation")
        cues = "  ".join(f"{cue}: {(found['cue'] == cue).sum()}" for cue in CUES)
        print(f"{fold:<5}  negation: {found.height} ({cues})  number: {part['number'].sum()}  ordinary: {part['ordinary'].sum()}")


if __name__ == "__main__":
    main()
