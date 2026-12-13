from pathlib import Path

from eurominenet_pilot.cache import package_directory, sha256_file


def test_prepared_cache_archive_is_deterministic(tmp_path: Path) -> None:
    source = tmp_path / "prepared"
    (source / "patches" / "train").mkdir(parents=True)
    (source / "normalization.json").write_text('{"mean": [1]}\n', encoding="utf-8")
    (source / "patches" / "train" / "sample.npz").write_bytes(b"patch")
    first = tmp_path / "first.tar.gz"
    second = tmp_path / "second.tar.gz"

    first_receipt = package_directory(source, first, arcname="bjorkdal-prepared")
    package_directory(source, second, arcname="bjorkdal-prepared")

    assert first_receipt["source_file_count"] == 2
    assert sha256_file(first) == sha256_file(second)
