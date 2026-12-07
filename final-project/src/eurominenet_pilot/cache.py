"""Deterministic archives and checksums for Drive-friendly prepared-data caches."""

from __future__ import annotations

import gzip
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_tar_info(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    return info


def _add_path(tar: tarfile.TarFile, path: Path, arcname: str) -> None:
    info = _normalized_tar_info(tar.gettarinfo(str(path), arcname=arcname))
    if path.is_file():
        with path.open("rb") as stream:
            tar.addfile(info, stream)
    else:
        tar.addfile(info)


def package_directory(
    source_root: Path,
    archive_path: Path,
    *,
    arcname: str | None = None,
    receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Create a reproducible .tar.gz archive with stable ordering and metadata."""
    source_root = source_root.resolve()
    if not source_root.is_dir():
        raise NotADirectoryError(source_root)
    if archive_path.suffixes[-2:] != [".tar", ".gz"]:
        raise ValueError("prepared cache archive must end in .tar.gz")

    files = sorted(path for path in source_root.rglob("*") if path.is_file())
    directories = sorted(path for path in source_root.rglob("*") if path.is_dir())
    archive_root = arcname or source_root.name
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        archive_path.open("wb") as raw_stream,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_stream, mtime=0) as gzip_stream,
        tarfile.open(fileobj=gzip_stream, mode="w") as tar,
    ):
        _add_path(tar, source_root, archive_root)
        for path in directories:
            relative = path.relative_to(source_root).as_posix()
            _add_path(tar, path, f"{archive_root}/{relative}")
        for path in files:
            relative = path.relative_to(source_root).as_posix()
            _add_path(tar, path, f"{archive_root}/{relative}")

    receipt = {
        "source_root": str(source_root),
        "archive": str(archive_path.resolve()),
        "archive_sha256": sha256_file(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
        "source_file_count": len(files),
        "source_size_bytes": sum(path.stat().st_size for path in files),
        "deterministic_metadata": True,
    }
    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
