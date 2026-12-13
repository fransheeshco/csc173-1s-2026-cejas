import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from eurominenet_pilot.cli import main
from eurominenet_pilot.identity import haversine_km, rank_site_candidates
from rasterio.transform import from_origin


def _write_candidate(root: Path, name: str, west: float, north: float) -> None:
    image_dir = root / "wrapper" / name / "image"
    image_dir.mkdir(parents=True)
    with rasterio.open(
        image_dir / "Year2015.tif",
        "w",
        driver="GTiff",
        width=100,
        height=100,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(west, north, 0.01, 0.01),
    ) as dst:
        dst.write(np.zeros((1, 100, 100), dtype=np.uint8))


def test_haversine_zero_distance() -> None:
    assert haversine_km(64.0, 20.0, 64.0, 20.0) == 0


def test_rank_site_candidates_requires_visual_confirmation(tmp_path: Path) -> None:
    _write_candidate(tmp_path, "Sweden_1", west=19.5, north=64.5)
    _write_candidate(tmp_path, "Sweden_2", west=21.0, north=66.0)

    report = rank_site_candidates(
        tmp_path,
        latitude=64.0,
        longitude=20.0,
        coordinate_source="Synthetic test reference",
    )

    assert report["spatial_match_status"] == "unique_containing_raster"
    assert report["unique_spatial_match"] == "Sweden_1"
    assert report["requires_visual_confirmation"] is True
    assert report["candidates"][0]["site_directory"] == "Sweden_1"


def test_configured_bjorkdal_reference_matches_published_dms() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "bjorkdal.json"
    location = json.loads(config_path.read_text(encoding="utf-8"))["reference_location_wgs84"]
    assert location["latitude"] == pytest.approx(64 + 56 / 60 + 7 / 3600)
    assert location["longitude"] == pytest.approx(20 + 35 / 60 + 26 / 3600)


def test_locate_site_cli_uses_cited_config_by_default(tmp_path: Path) -> None:
    _write_candidate(tmp_path, "Sweden_8", west=20.1, north=65.4)
    config_path = Path(__file__).parents[1] / "configs" / "bjorkdal.json"
    output_path = tmp_path / "identity.json"
    exit_code = main(
        [
            "locate-site",
            str(tmp_path),
            "--config",
            str(config_path),
            "--output",
            str(output_path),
        ]
    )
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert exit_code == 0
    assert report["unique_spatial_match"] == "Sweden_8"
    assert "NI 43-101" in report["coordinate_source"]
