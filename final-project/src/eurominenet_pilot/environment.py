"""Runtime inventory for local and Colab reproducibility records."""

from __future__ import annotations

import importlib.metadata
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .acquisition import ARCHIVE_SIZE_BYTES

PACKAGES = (
    "numpy",
    "rasterio",
    "torch",
    "torchvision",
    "scikit-learn",
    "matplotlib",
)


def environment_report(storage_path: Path) -> dict[str, Any]:
    versions: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    usage = shutil.disk_usage(storage_path.resolve())
    python_supported = (3, 10) <= sys.version_info[:2] <= (3, 12)
    minimum_free_bytes = ARCHIVE_SIZE_BYTES * 3
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "recommended_for_training": "3.11",
            "supported_training_range": "3.10-3.12",
            "within_supported_training_range": python_supported,
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "packages": versions,
        "storage": {
            "path": str(storage_path.resolve()),
            "total_bytes": usage.total,
            "used_bytes": usage.used,
            "free_bytes": usage.free,
            "minimum_recommended_free_bytes": minimum_free_bytes,
            "archive_workspace_ready": usage.free >= minimum_free_bytes,
            "capacity_rule": "3x archive size for archive, extraction, and temporary overhead",
        },
        "archive_download_implemented": False,
        "archive_download_requires_explicit_approval": True,
    }
