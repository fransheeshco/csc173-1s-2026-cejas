"""Leakage-aware patch loading and synchronized bitemporal augmentation."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset


@dataclass(frozen=True)
class PatchRecord:
    patch_id: str
    split: str
    year_a: int
    year_b: int
    path: Path


def _augmentation_code(seed: int, epoch: int, patch_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{epoch}:{patch_id}".encode()).digest()
    return int.from_bytes(digest[:2], "big")


def _augment(
    image_a: NDArray[np.float32],
    image_b: NDArray[np.float32],
    target: NDArray[np.uint8],
    valid: NDArray[np.uint8],
    code: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.uint8], NDArray[np.uint8]]:
    rotation = code % 4
    horizontal = bool(code & 4)
    vertical = bool(code & 8)
    arrays: list[NDArray[np.generic]] = [image_a, image_b, target, valid]
    spatial_axes = [(1, 2), (1, 2), (0, 1), (0, 1)]
    transformed: list[NDArray[np.generic]] = []
    for array, axes in zip(arrays, spatial_axes, strict=True):
        result = np.rot90(array, rotation, axes=axes)
        if horizontal:
            result = np.flip(result, axis=axes[1])
        if vertical:
            result = np.flip(result, axis=axes[0])
        transformed.append(np.ascontiguousarray(result))
    return transformed[0], transformed[1], transformed[2], transformed[3]  # type: ignore[return-value]


class PatchDataset(Dataset[dict[str, Tensor | str | int]]):
    """Load one endpoint split while making test access an explicit evaluation action."""

    def __init__(
        self,
        prepared_root: Path,
        split: str,
        *,
        augment: bool = False,
        augmentation_seed: int = 173,
        allow_test: bool = False,
        band_indices: list[int] | None = None,
    ) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"unsupported split: {split}")
        if split == "test" and not allow_test:
            raise PermissionError("test patches are locked until final evaluation")
        self.prepared_root = prepared_root
        self.split = split
        self.augment = augment
        self.augmentation_seed = augmentation_seed
        self.band_indices = band_indices
        self.epoch = 0
        with (prepared_root / "patch_manifest.csv").open(newline="", encoding="utf-8") as stream:
            rows = [row for row in csv.DictReader(stream) if row["split"] == split]
        self.records = [
            PatchRecord(
                patch_id=row["patch_id"],
                split=row["split"],
                year_a=int(row["year_a"]),
                year_b=int(row["year_b"]),
                path=prepared_root / row["path"],
            )
            for row in rows
        ]
        if not self.records:
            raise ValueError(f"manifest has no {split} patches")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Tensor | str | int]:
        record = self.records[index]
        with np.load(record.path) as patch:
            image_a = patch["image_a"].astype(np.float32, copy=False)
            image_b = patch["image_b"].astype(np.float32, copy=False)
            target = patch["target"].astype(np.uint8, copy=False)
            valid = patch["valid"].astype(np.uint8, copy=False)
        if self.band_indices is not None:
            image_a = image_a[self.band_indices]
            image_b = image_b[self.band_indices]
        if self.augment:
            code = _augmentation_code(
                self.augmentation_seed, self.epoch, record.patch_id
            )
            image_a, image_b, target, valid = _augment(
                image_a, image_b, target, valid, code
            )
        return {
            "image_a": torch.from_numpy(np.ascontiguousarray(image_a)),
            "image_b": torch.from_numpy(np.ascontiguousarray(image_b)),
            "target": torch.from_numpy(np.ascontiguousarray(target)).float().unsqueeze(0),
            "valid": torch.from_numpy(np.ascontiguousarray(valid)).bool().unsqueeze(0),
            "patch_id": record.patch_id,
            "year_a": record.year_a,
            "year_b": record.year_b,
        }
