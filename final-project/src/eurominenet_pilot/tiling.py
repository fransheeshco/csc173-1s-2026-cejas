"""Deterministic, edge-covering patch coordinates."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class PatchWindow:
    row: int
    col: int
    height: int
    width: int


def axis_starts(length: int, patch_size: int, stride: int) -> list[int]:
    if length <= 0 or patch_size <= 0 or stride <= 0:
        raise ValueError("length, patch_size, and stride must be positive")
    if length < patch_size:
        raise ValueError(
            f"raster axis ({length}) is smaller than patch size ({patch_size}); "
            "explicit padding policy is required"
        )
    starts = list(range(0, length - patch_size + 1, stride))
    edge = length - patch_size
    if starts[-1] != edge:
        starts.append(edge)
    return starts


def generate_windows(height: int, width: int, patch_size: int, stride: int) -> list[PatchWindow]:
    return [
        PatchWindow(row, col, patch_size, patch_size)
        for row in axis_starts(height, patch_size, stride)
        for col in axis_starts(width, patch_size, stride)
    ]
