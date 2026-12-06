"""Temporal pair generation and endpoint-year partitions."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True, order=True)
class YearPair:
    year_a: int
    year_b: int
    split: str

    def __post_init__(self) -> None:
        if self.year_a >= self.year_b:
            raise ValueError("year_a must be earlier than year_b")


def endpoint_split(year_b: int) -> str:
    """Return the predeclared split for a pair's later endpoint year."""
    if 2016 <= year_b <= 2021:
        return "train"
    if year_b == 2022:
        return "validation"
    if year_b in (2023, 2024):
        return "test"
    raise ValueError(f"unsupported endpoint year: {year_b}")


def generate_pairs(years: Iterable[int] = range(2015, 2025)) -> list[YearPair]:
    ordered_years = sorted(set(years))
    if ordered_years != list(range(2015, 2025)):
        raise ValueError("the pilot requires the complete 2015-2024 annual sequence")
    return [YearPair(a, b, endpoint_split(b)) for a, b in combinations(ordered_years, 2)]
