"""Prepare matched optical, texture, and radar stacks for the Björkdal pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import rasterio

from .io import annual_paths, read_image, validate_site
from .radar import YEARS
from .splits import generate_pairs

TEXTURE_BAND = "B11_GLCM_CONTRAST"
RADAR_BAND = "S1_VH_DB"
INPUTS = {
    "optical": (),
    "optical-texture": (TEXTURE_BAND,),
    "optical-radar": (RADAR_BAND,),
    "optical-texture-radar": (TEXTURE_BAND, RADAR_BAND),
}


def _window_sums(values: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    rows, cols = window
    integral = np.pad(values, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (
        integral[rows:, cols:]
        - integral[rows:, :-cols]
        - integral[:-rows, cols:]
        + integral[:-rows, :-cols]
    )


def glcm_contrast(
    swir: np.ndarray, valid: np.ndarray, low: float, high: float, *, levels: int = 32
) -> np.ndarray:
    """5×5 GLCM contrast, pooled across four one-pixel directions and valid pairs."""
    if high <= low or min(swir.shape) < 5:
        raise ValueError("GLCM needs distinct quantization bounds and an image at least 5×5")
    scaled = (np.where(valid, swir, low) - low) * levels / (high - low)
    quantized = np.clip(scaled, 0, levels - 1).astype(np.int16)
    q = np.pad(quantized, 2)
    mask = np.pad(valid, 2)
    h, w = q.shape
    weighted = np.zeros_like(swir, dtype=np.float64)
    counts = np.zeros_like(swir, dtype=np.int64)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = (slice(0, h - dy), slice(max(-dx, 0), w - max(dx, 0)))
        b = (slice(dy, h), slice(max(dx, 0), w - max(-dx, 0)))
        pair_valid = mask[a] & mask[b]
        distance_squared = (q[a] - q[b]) ** 2
        window = (5 - dy, 5 - abs(dx))
        weighted += _window_sums(distance_squared * pair_valid, window)
        counts += _window_sums(pair_valid, window)
    output = np.full(swir.shape, np.nan, dtype=np.float32)
    np.divide(weighted, counts, out=output, where=valid & (counts > 0))
    return output


def build_input_stacks(site: Path, radar: Path, output: Path, config: dict) -> dict:
    """Materialize four sites with identical grids, labels and valid-pixel masks."""
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    optical_bands = config["imagery"]["bands"]
    swir_index = optical_bands.index("B11")
    validate_site(site, bands=len(optical_bands))
    coverage_path = radar / "coverage.json"
    coverage = json.loads(coverage_path.read_text())
    train_years = sorted(
        {
            year
            for pair in generate_pairs()
            if pair.split == "train"
            for year in (pair.year_a, pair.year_b)
        }
    )
    training_swir = []
    for year in train_years:
        image, valid, _ = read_image(annual_paths(site, year)[0])
        training_swir.append(image[swir_index, valid])
    low, high = np.percentile(np.concatenate(training_swir), [2, 98]).tolist()
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "radar_coverage_sha256": hashlib.sha256(coverage_path.read_bytes()).hexdigest(),
        "texture": {
            "band": "B11",
            "window": 5,
            "levels": 32,
            "training_percentiles": [2, 98],
            "source_years": train_years,
            "bounds": [low, high],
        },
        "variants": {name: [*optical_bands, *extra] for name, extra in INPUTS.items()},
        "common_valid_pixels": {},
    }
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "inputs"
        for name, bands in summary["variants"].items():
            variant = stage / name
            (variant / "image").mkdir(parents=True)
            (variant / "label").mkdir()
            site_config = {**config, "imagery": {**config["imagery"], "bands": bands}}
            (variant / "site.json").write_text(json.dumps(site_config, indent=2) + "\n")
        for year in YEARS:
            image_path, label_path = annual_paths(site, year)
            optical, valid, _ = read_image(image_path)
            radar_path = radar / f"Year{year}.tif"
            digest = hashlib.sha256(radar_path.read_bytes()).hexdigest()
            if coverage["annual"][str(year)]["sha256"] != digest:
                raise ValueError(f"{radar_path.name} differs from the coverage report")
            with rasterio.open(image_path) as reference, rasterio.open(radar_path) as src:
                if (
                    src.crs != reference.crs
                    or src.transform != reference.transform
                    or src.shape != reference.shape
                    or src.count != 2
                ):
                    raise ValueError(f"Radar raster is unaligned for {year}")
                vh = src.read(1, masked=True).filled(np.nan)
                profile = reference.profile
            texture = glcm_contrast(optical[swir_index], valid, low, high)
            features = {TEXTURE_BAND: texture, RADAR_BAND: vh}
            common = valid & np.isfinite(texture) & np.isfinite(vh)
            summary["common_valid_pixels"][year] = int(common.sum())
            if not common.any():
                raise ValueError(f"No common valid pixels for {year}")
            for name, extra in INPUTS.items():
                target_path, target_label = annual_paths(stage / name, year)
                stack = np.stack([*optical, *(features[band] for band in extra)]).astype(np.float32)
                stack[:, ~common] = np.nan
                bands = summary["variants"][name]
                with rasterio.open(
                    target_path,
                    "w",
                    **{
                        **profile,
                        "count": len(bands),
                        "dtype": "float32",
                        "nodata": np.nan,
                    },
                ) as target:
                    target.write(stack)
                    target.descriptions = tuple(bands)
                shutil.copyfile(label_path, target_label)
        (stage / "inputs.json").write_text(json.dumps(summary, indent=2) + "\n")
        stage.rename(output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("radar", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("final-project/configs/bjorkdal.json"))
    args = parser.parse_args()
    print(
        json.dumps(
            build_input_stacks(
                args.site, args.radar, args.output, json.loads(args.config.read_text())
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
