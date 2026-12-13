import hashlib
import zipfile
from pathlib import Path

from eurominenet_pilot.acquisition import inventory_archive, verify_archive


def _fixture_archive(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for site in ("Sweden_1", "Sweden_2"):
            for year in range(2015, 2025):
                archive.writestr(f"EuroMineNet/{site}/image/Year{year}.tif", b"image")
                archive.writestr(f"EuroMineNet/{site}/label/Year{year}.tif", b"label")


def test_verify_archive_produces_structured_receipt(tmp_path: Path) -> None:
    archive_path = tmp_path / "EuroMineNet.zip"
    _fixture_archive(archive_path)
    payload = archive_path.read_bytes()
    receipt = verify_archive(
        archive_path,
        expected_size=len(payload),
        expected_md5=hashlib.md5(payload).hexdigest(),
    )
    assert receipt["verified"] is True
    assert all(receipt["checks"].values())


def test_inventory_lists_sites_without_extraction(tmp_path: Path) -> None:
    archive_path = tmp_path / "EuroMineNet.zip"
    _fixture_archive(archive_path)
    inventory = inventory_archive(archive_path)
    assert inventory["site_count"] == 2
    assert inventory["swedish_site_directories"] == ["Sweden_1", "Sweden_2"]
    assert all(site["annual_files_complete"] for site in inventory["sites"])
    assert not (tmp_path / "EuroMineNet").exists()
