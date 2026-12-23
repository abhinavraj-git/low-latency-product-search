import pytest

from product_search.data.slices import has_number, negation


@pytest.mark.parametrize(
    "query, cue, excluded",
    [
        ("shirt without stripes", "without", "stripes"),
        ("Laptop not Chromebook", "not", "chromebook"),
        ("shoes no laces men", "no", "laces men"),
        ("sugar free dark chocolate", "free", "sugar"),
        ("latex-free gloves", "free", "latex"),
    ],
)
def test_finds_what_the_shopper_rules_out(query, cue, excluded):
    assert negation(query) == (cue, excluded)


@pytest.mark.parametrize(
    "query",
    [
        "gazebo with or without screen",
        "gmc yukon rear ac blower not working",
        "do not disturb sign",
        "it's not complicated katie lee",
        "no show socks",
        "hands free cordless phone",
        "free shipping",
        "notebook",
        "nova lamp",
        "stainless steel pan",
    ],
)
def test_ignores_phrases_that_rule_nothing_out(query):
    assert negation(query) == (None, None)


@pytest.mark.parametrize(
    "query",
    [
        "64gb memory card",
        "8 x 10 frame",
        "girls coat size 8",
        '6" shower head',
        "1/2 hp motor",
    ],
)
def test_finds_numbers_with_a_unit(query):
    assert has_number(query)


@pytest.mark.parametrize(
    "query", ["iphone 11 case", "galaxy s10", "red shoes", "lg oled65c9"]
)
def test_model_numbers_are_not_amounts(query):
    assert not has_number(query)
