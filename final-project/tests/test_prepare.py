import csv
from pathlib import Path

import numpy as np
import pytest
import rasterio
from eurominenet_pilot.prepare import prepare_patches
from rasterio.transform import from_origin


def _write_fixture_site(root: Path, *, georeference_labels: bool = True) -> None:
    (root / "image").mkdir(parents=True)
    (root / "label").mkdir()
    transform = from_origin(500_000, 7_200_000, 10, 10)
    for year in range(2015, 2025):
        image = np.full((10, 128, 128), year - 2015, dtype=np.uint16)
        label = np.zeros((128, 128), dtype=np.uint8)
        if year >= 2020:
            label[32:64, 32:64] = 255
        with rasterio.open(
            root / "image" / f"Year{year}.tif",
            "w",
            driver="GTiff",
            width=128,
            height=128,
            count=10,
            dtype=image.dtype,
            crs="EPSG:32633",
            transform=transform,
        ) as dst:
            dst.write(image)
        label_options = {"crs": "EPSG:32633", "transform": transform} if georeference_labels else {}
        with rasterio.open(
            root / "label" / f"Year{year}.tif",
            "w",
            driver="GTiff",
            width=128,
            height=128,
            count=1,
            dtype=label.dtype,
            **label_options,
        ) as dst:
            dst.write(label, 1)


def test_prepare_pipeline_on_synthetic_geotiffs(tmp_path: Path) -> None:
    site_root = tmp_path / "Sweden_verified"
    output_root = tmp_path / "prepared"
    _write_fixture_site(site_root)
    config = {
        "patches": {
            "size": 128,
            "stride": 64,
            "max_invalid_fraction": 0.2,
            "negative_to_positive_ratio": 3.0,
            "minimum_negative_patches_per_pair": 1,
            "sampling_seed": 173,
        }
    }

    result = prepare_patches(site_root, output_root, config)

    assert result["patches"] == 45
    assert result["normalization"]["source_years"] == list(range(2015, 2022))
    with (output_root / "patch_manifest.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    expansion_row = next(row for row in rows if row["patch_id"].startswith("2019_2020_"))
    patch = np.load(output_root / expansion_row["path"])
    assert patch["target"].sum() == 32 * 32
    assert patch["image_a"].shape == (10, 128, 128)
    assert patch["image_b"].shape == (10, 128, 128)


def test_prepare_accepts_dimension_aligned_ungeoreferenced_labels(tmp_path: Path) -> None:
    site_root = tmp_path / "Sweden_verified"
    output_root = tmp_path / "prepared"
    _write_fixture_site(site_root, georeference_labels=False)
    config = {
        "patches": {
            "size": 128,
            "stride": 64,
            "max_invalid_fraction": 0.2,
            "negative_to_positive_ratio": 3.0,
            "minimum_negative_patches_per_pair": 1,
            "sampling_seed": 173,
        }
    }

    result = prepare_patches(site_root, output_root, config)

    assert result["patches"] == 45


def test_prepare_rejects_conflicting_explicit_label_georeference(tmp_path: Path) -> None:
    site_root = tmp_path / "Sweden_verified"
    output_root = tmp_path / "prepared"
    _write_fixture_site(site_root)
    conflicting_transform = from_origin(600_000, 7_200_000, 10, 10)
    label_path = site_root / "label" / "Year2015.tif"
    with rasterio.open(label_path, "r+") as dataset:
        dataset.transform = conflicting_transform
    config = {
        "patches": {
            "size": 128,
            "stride": 64,
            "max_invalid_fraction": 0.2,
            "negative_to_positive_ratio": 3.0,
            "minimum_negative_patches_per_pair": 1,
            "sampling_seed": 173,
        }
    }

    with pytest.raises(ValueError, match="georeferencing differs"):
        prepare_patches(site_root, output_root, config)
