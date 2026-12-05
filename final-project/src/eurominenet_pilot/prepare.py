"""End-to-end preparation of normalized, sampled bitemporal patches."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .io import annual_paths, read_image, read_label, validate_site
from .splits import YearPair, generate_pairs
from .stats import RunningBandStats
from .targets import expansion_mask
from .tiling import PatchWindow, generate_windows


def file_md5(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()  # noqa: S324 - required to verify the publisher's checksum
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calculate_training_stats(site_root: Path, bands: int = 10) -> RunningBandStats:
    stats = RunningBandStats.empty(bands)
    # Every input year appearing in training pairs is 2015-2021. Later years are excluded.
    for year in range(2015, 2022):
        image_path, _ = annual_paths(site_root, year)
        image, valid, _ = read_image(image_path)
        stats.update(image, valid)
    return stats


def _patch_id(pair: YearPair, window: PatchWindow) -> str:
    return f"{pair.year_a}_{pair.year_b}_r{window.row:05d}_c{window.col:05d}"


def _stable_rank(seed: int, patch_id: str) -> str:
    return hashlib.sha256(f"{seed}:{patch_id}".encode()).hexdigest()


def _select_windows(
    candidates: list[tuple[PatchWindow, int, float]],
    pair: YearPair,
    ratio: float,
    minimum_negatives: int,
    seed: int,
) -> list[tuple[PatchWindow, int, float]]:
    positives = [item for item in candidates if item[1] > 0]
    negatives = [item for item in candidates if item[1] == 0]
    negative_limit = max(minimum_negatives, int(len(positives) * ratio))
    negatives.sort(key=lambda item: _stable_rank(seed, _patch_id(pair, item[0])))
    return sorted(positives + negatives[:negative_limit], key=lambda item: item[0])


def prepare_patches(site_root: Path, output_root: Path, config: dict[str, Any]) -> dict[str, Any]:
    validate_site(site_root)
    patch_config = config["patches"]
    stats = calculate_training_stats(site_root)
    if np.any(stats.std == 0):
        raise ValueError("at least one training band has zero variance")

    output_root.mkdir(parents=True, exist_ok=True)
    stats_payload = {
        "source_years": list(range(2015, 2022)),
        "valid_pixel_count": stats.count,
        "mean": stats.mean.tolist(),
        "std": stats.std.tolist(),
    }
    (output_root / "normalization.json").write_text(
        json.dumps(stats_payload, indent=2) + "\n", encoding="utf-8"
    )

    rows: list[dict[str, Any]] = []
    for pair in generate_pairs():
        image_a, valid_a, spec_a = read_image(annual_paths(site_root, pair.year_a)[0])
        image_b, valid_b, spec_b = read_image(annual_paths(site_root, pair.year_b)[0])
        mask_a, _ = read_label(annual_paths(site_root, pair.year_a)[1])
        mask_b, _ = read_label(annual_paths(site_root, pair.year_b)[1])
        if (spec_a.width, spec_a.height) != (spec_b.width, spec_b.height):
            raise ValueError(f"unaligned pair: {pair.year_a}-{pair.year_b}")
        target = expansion_mask(mask_a, mask_b)
        valid = valid_a & valid_b
        windows = generate_windows(
            spec_a.height, spec_a.width, patch_config["size"], patch_config["stride"]
        )
        candidates: list[tuple[PatchWindow, int, float]] = []
        for window in windows:
            rs = slice(window.row, window.row + window.height)
            cs = slice(window.col, window.col + window.width)
            invalid_fraction = float(1.0 - valid[rs, cs].mean())
            if invalid_fraction <= patch_config["max_invalid_fraction"]:
                candidates.append((window, int(target[rs, cs].sum()), invalid_fraction))
        selected = _select_windows(
            candidates,
            pair,
            patch_config["negative_to_positive_ratio"],
            patch_config["minimum_negative_patches_per_pair"],
            patch_config["sampling_seed"],
        )
        pair_dir = output_root / "patches" / pair.split / f"{pair.year_a}_{pair.year_b}"
        pair_dir.mkdir(parents=True, exist_ok=True)
        for window, positive_pixels, invalid_fraction in selected:
            rs = slice(window.row, window.row + window.height)
            cs = slice(window.col, window.col + window.width)
            patch_id = _patch_id(pair, window)
            path = pair_dir / f"{patch_id}.npz"
            normalized_a = (image_a[:, rs, cs] - stats.mean[:, None, None]) / stats.std[:, None, None]
            normalized_b = (image_b[:, rs, cs] - stats.mean[:, None, None]) / stats.std[:, None, None]
            np.savez_compressed(
                path,
                image_a=normalized_a.astype(np.float32),
                image_b=normalized_b.astype(np.float32),
                target=target[rs, cs].astype(np.uint8),
                valid=valid[rs, cs].astype(np.uint8),
            )
            rows.append(
                {
                    "patch_id": patch_id,
                    "split": pair.split,
                    "year_a": pair.year_a,
                    "year_b": pair.year_b,
                    **asdict(window),
                    "positive_pixels": positive_pixels,
                    "invalid_fraction": f"{invalid_fraction:.8f}",
                    "path": str(path.relative_to(output_root)),
                }
            )

    manifest_path = output_root / "patch_manifest.csv"
    fieldnames = list(rows[0]) if rows else ["patch_id"]
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return {"patches": len(rows), "manifest": str(manifest_path), "normalization": stats_payload}
