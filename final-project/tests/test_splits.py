from collections import Counter

import pytest

from eurominenet_pilot.splits import YearPair, generate_pairs


def test_endpoint_split_counts_are_predeclared() -> None:
    pairs = generate_pairs()
    assert len(pairs) == 45
    assert Counter(pair.split for pair in pairs) == {
        "train": 21,
        "validation": 7,
        "test": 17,
    }
    assert all(pair.year_b <= 2021 for pair in pairs if pair.split == "train")
    assert all(pair.year_b == 2022 for pair in pairs if pair.split == "validation")
    assert all(pair.year_b >= 2023 for pair in pairs if pair.split == "test")


def test_pair_order_is_enforced() -> None:
    with pytest.raises(ValueError):
        YearPair(2020, 2020, "train")
