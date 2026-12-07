import csv
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eurominenet_pilot.dataset import PatchDataset


def _prepared_fixture(root: Path) -> None:
    patch_dir = root / "patches" / "train" / "2015_2016"
    patch_dir.mkdir(parents=True)
    patch_path = patch_dir / "sample.npz"
    image_a = np.arange(10 * 4 * 4, dtype=np.float32).reshape(10, 4, 4)
    image_b = image_a + 1000
    target = np.zeros((4, 4), dtype=np.uint8)
    target[0, 1] = 1
    valid = np.ones((4, 4), dtype=np.uint8)
    np.savez_compressed(
        patch_path, image_a=image_a, image_b=image_b, target=target, valid=valid
    )
    rows = [
        {
            "patch_id": "sample",
            "split": "train",
            "year_a": 2015,
            "year_b": 2016,
            "path": str(patch_path.relative_to(root)),
        },
        {
            "patch_id": "test-sample",
            "split": "test",
            "year_a": 2015,
            "year_b": 2023,
            "path": str(patch_path.relative_to(root)),
        },
    ]
    with (root / "patch_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_test_split_is_locked_by_default(tmp_path: Path) -> None:
    _prepared_fixture(tmp_path)
    with pytest.raises(PermissionError, match="locked"):
        PatchDataset(tmp_path, "test")


def test_synchronized_augmentation_is_repeatable_and_preserves_pair_offset(
    tmp_path: Path,
) -> None:
    _prepared_fixture(tmp_path)
    dataset = PatchDataset(tmp_path, "train", augment=True, augmentation_seed=173)
    dataset.set_epoch(4)

    first = dataset[0]
    second = dataset[0]

    assert torch.equal(first["image_a"], second["image_a"])
    assert torch.equal(first["target"], second["target"])
    assert torch.all(first["image_b"] - first["image_a"] == 1000)
