"""Read-only archive verification and inventory helpers."""

from __future__ import annotations

import hashlib
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

ARCHIVE_NAME = "EuroMineNet.zip"
ARCHIVE_SIZE_BYTES = 18_378_458_649
ARCHIVE_MD5 = "dce6d4663148e5c5ffd630c0683d828a"
DATASET_DOI = "10.14278/rodare.4656"
DATASET_RECORD_URL = "https://rodare.hzdr.de/record/4656"


def file_md5(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Return the publisher-comparable MD5 digest without loading the file into memory."""
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive(
    path: Path,
    *,
    expected_size: int = ARCHIVE_SIZE_BYTES,
    expected_md5: str = ARCHIVE_MD5,
) -> dict[str, Any]:
    """Verify an existing archive and return a durable provenance receipt."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    size = resolved.stat().st_size
    digest = file_md5(resolved)
    checks = {
        "size_matches": size == expected_size,
        "md5_matches": digest.lower() == expected_md5.lower(),
        "zip_is_readable": zipfile.is_zipfile(resolved),
    }
    return {
        "schema_version": 1,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_doi": DATASET_DOI,
        "dataset_record_url": DATASET_RECORD_URL,
        "archive_path": str(resolved),
        "archive_name": resolved.name,
        "size_bytes": size,
        "expected_size_bytes": expected_size,
        "md5": digest,
        "expected_md5": expected_md5,
        "checks": checks,
        "verified": all(checks.values()),
    }


def _site_from_member(member: str) -> tuple[str, str] | None:
    """Return (site, relative member) for either wrapped or unwrapped archives."""
    parts = [part for part in PurePosixPath(member).parts if part not in ("", ".")]
    for marker in ("image", "label"):
        if marker in parts:
            marker_index = parts.index(marker)
            if marker_index == 0:
                return None
            site = parts[marker_index - 1]
            relative = "/".join(parts[marker_index:])
            return site, relative
    return None


def inventory_archive(path: Path) -> dict[str, Any]:
    """Inspect the ZIP central directory without extracting any dataset content."""
    if not zipfile.is_zipfile(path):
        raise ValueError(f"not a readable ZIP archive: {path}")
    members_by_site: dict[str, set[str]] = defaultdict(set)
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            parsed = _site_from_member(info.filename)
            if parsed is not None and not info.is_dir():
                site, relative = parsed
                members_by_site[site].add(relative)

    required = {
        *(f"image/Year{year}.tif" for year in range(2015, 2025)),
        *(f"label/Year{year}.tif" for year in range(2015, 2025)),
    }
    sites = []
    for site, members in sorted(members_by_site.items()):
        missing = sorted(required - members)
        sites.append(
            {
                "site_directory": site,
                "country_prefix": site.split("_", 1)[0],
                "annual_files_complete": not missing,
                "missing_annual_files": missing,
                "recognized_member_count": len(members),
            }
        )
    return {
        "schema_version": 1,
        "archive_path": str(path.resolve()),
        "inspection_scope": "ZIP central directory only; file payloads were not extracted or tested",
        "site_count": len(sites),
        "swedish_site_directories": [
            record["site_directory"]
            for record in sites
            if record["site_directory"].startswith("Sweden_")
        ],
        "sites": sites,
    }
