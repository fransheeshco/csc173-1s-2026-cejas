"""Build annual Björkdal Sentinel-1 VH composites on the EuroMineNet grid."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import RasterioError
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

from .io import annual_paths, read_image
from .splits import generate_pairs
from .tiling import generate_windows

CATALOG = "https://planetarycomputer.microsoft.com"
COLLECTION = "sentinel-1-rtc"
YEARS = range(2015, 2025)
TRACK = 95
MIN_OBSERVATIONS = 3


def _get_json(url: str) -> dict:
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def _search(year: int, bounds: tuple[float, ...]) -> list[dict]:
    query = urlencode(
        {
            "collections": COLLECTION,
            "bbox": ",".join(map(str, bounds)),
            "datetime": f"{year}-06-01T00:00:00Z/{year}-09-30T23:59:59Z",
            "limit": 100,
        }
    )
    url = f"{CATALOG}/api/stac/v1/search?{query}"
    selected = {}
    while url:
        page = _get_json(url)
        for item in page["features"]:
            props = item["properties"]
            if (
                props["sat:orbit_state"] == "descending"
                and props["sat:relative_orbit"] == TRACK
                and props["sar:instrument_mode"] == "IW"
                and set(props["sar:polarizations"]) == {"VV", "VH"}
                and "vh" in item["assets"]
            ):
                selected[item["id"]] = item
        url = next((link["href"] for link in page["links"] if link["rel"] == "next"), None)
    return [selected[key] for key in sorted(selected)]


def _aligned_power(url: str, grid: dict) -> np.ndarray:
    with (
        rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            GDAL_HTTP_TIMEOUT="25",
            GDAL_HTTP_MAX_RETRY="2",
        ),
        rasterio.open(url) as source,
        WarpedVRT(
            source, **grid, dtype="float32", nodata=np.nan, resampling=Resampling.bilinear
        ) as projected,
    ):
        values = projected.read(1, masked=True).filled(np.nan)
    values[~np.isfinite(values) | (values <= 0)] = np.nan
    return values


def _composite(acquisitions: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Reduce one power observation per overpass, then convert power to dB."""
    stack = np.stack(acquisitions)
    counts = np.isfinite(stack).sum(axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        median = np.nanmedian(stack, axis=0)
    median[counts < MIN_OBSERVATIONS] = np.nan
    return 10 * np.log10(median), counts


def _report_pairs(optical_valid: dict, radar_valid: dict, config: dict) -> list[dict]:
    rows = []
    for pair in generate_pairs():
        optical = optical_valid[pair.year_a] & optical_valid[pair.year_b]
        common = optical & radar_valid[pair.year_a] & radar_valid[pair.year_b]
        windows = generate_windows(*common.shape, config["size"], config["stride"])
        usable_windows = sum(
            1 - common[w.row : w.row + w.height, w.col : w.col + w.width].mean()
            <= config["max_invalid_fraction"]
            for w in windows
        )
        rows.append(
            {
                "earlier": pair.year_a,
                "later": pair.year_b,
                "split": pair.split,
                "optical_valid_pixels": int(optical.sum()),
                "common_valid_pixels": int(common.sum()),
                "usable_windows": int(usable_windows),
                "total_windows": len(windows),
            }
        )
    return rows


def build_radar(site: Path, output: Path, patch_config: dict, workers: int = 6) -> dict:
    reference = annual_paths(site, YEARS.start)[0]
    optical_valid = {}
    with rasterio.open(reference) as src:
        grid = {
            "crs": src.crs,
            "transform": src.transform,
            "width": src.width,
            "height": src.height,
        }
        bounds = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
    for year in YEARS:
        path = annual_paths(site, year)[0]
        _, valid, _ = read_image(path)
        with rasterio.open(path) as src:
            if any(getattr(src, key) != value for key, value in grid.items()):
                raise ValueError(f"{path.name} does not match the Björkdal reference grid")
        optical_valid[year] = valid

    output.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(repr(grid).encode()).hexdigest()[:16]
    cache = output / ".scene-cache" / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    radar_valid = {}
    annual = {}

    def read_item(item: dict, tokens: dict) -> np.ndarray:
        item_id = item["id"]
        if not item_id.replace("_", "").isalnum():
            raise ValueError("unexpected Planetary Computer item ID")
        saved = cache / f"{item_id}.npy"
        if saved.exists():
            return np.load(saved, allow_pickle=False)
        url = item["assets"]["vh"]["href"]
        parts = urlsplit(url)
        account = parts.hostname.split(".")[0]
        container = parts.path.split("/")[1]
        try:
            values = _aligned_power(f"{url}?{tokens[account, container]}", grid)
        except RasterioError:
            raise RuntimeError(f"Could not read the VH raster for {item_id}") from None
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".npy", delete=False) as temp:
            np.save(temp, values, allow_pickle=False)
        Path(temp.name).replace(saved)
        return values

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for year in YEARS:
            items = _search(year, bounds)
            groups = defaultdict(list)
            accounts = set()
            for item in items:
                props = item["properties"]
                groups[props["platform"], props["sat:absolute_orbit"]].append(item["id"])
                if not (cache / f"{item['id']}.npy").exists():
                    url = urlsplit(item["assets"]["vh"]["href"])
                    accounts.add((url.hostname.split(".")[0], url.path.split("/")[1]))
            if len(groups) < MIN_OBSERVATIONS:
                raise ValueError(f"{year} has only {len(groups)} matching radar overpasses")
            tokens = {
                (account, container): _get_json(
                    f"{CATALOG}/api/sas/v1/token/{account}/{container}"
                )["token"]
                for account, container in sorted(accounts)
            }
            acquisitions = {}
            for item, values in zip(items, pool.map(partial(read_item, tokens=tokens), items)):
                p = item["properties"]
                key = (p["platform"], p["sat:absolute_orbit"])
                if key in acquisitions:
                    np.copyto(acquisitions[key], values, where=~np.isfinite(acquisitions[key]))
                else:
                    acquisitions[key] = values
            vh, counts = _composite(list(acquisitions.values()))
            valid = np.isfinite(vh)
            if not valid.any() or np.ptp(vh[valid]) == 0:
                raise ValueError(f"{year} yielded no usable VH contrast on the reference grid")
            target = output / f"Year{year}.tif"
            with tempfile.TemporaryDirectory(dir=output) as scratch:
                temporary = Path(scratch) / target.name
                with rasterio.open(
                    temporary,
                    "w",
                    **grid,
                    driver="GTiff",
                    count=2,
                    dtype="float32",
                    nodata=np.nan,
                    compress="deflate",
                    predictor=3,
                ) as dst:
                    dst.write(vh, 1)
                    dst.write(counts.astype(np.float32), 2)
                    dst.set_band_description(1, "Sentinel-1 VH median RTC backscatter (dB)")
                    dst.set_band_description(2, "Valid overpass count")
                    dst.update_tags(year=year, relative_orbit=TRACK, orbit_state="descending")
                temporary.replace(target)
            radar_valid[year] = valid
            annual[year] = {
                "file": target.name,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "overpasses": len(groups),
                "item_ids": [item["id"] for item in items],
                "valid_pixels": int(valid.sum()),
                "total_pixels": valid.size,
                "min_observations": int(counts.min()),
                "max_observations": int(counts.max()),
                "vh_db_p01_p50_p99": np.percentile(vh[valid], [1, 50, 99]).tolist(),
            }
            print(
                f"{year}: {len(groups)} overpasses, {valid.mean():.2%} valid VH pixels", flush=True
            )

    pairs = _report_pairs(optical_valid, radar_valid, patch_config)
    report = {
        "source": f"{CATALOG}/dataset/{COLLECTION}",
        "season": "June 1 through September 30, UTC",
        "orbit_state": "descending",
        "relative_orbit": TRACK,
        "minimum_observations_per_pixel": MIN_OBSERVATIONS,
        "method": "bilinear reprojection, per-overpass mosaic, median of linear VH power, dB",
        "grid": {**grid, "crs": str(grid["crs"]), "transform": tuple(grid["transform"])[:6]},
        "annual": annual,
        "pairs": pairs,
        "usable_pairs": sum(row["usable_windows"] > 0 for row in pairs),
        "pairs_with_full_optical_coverage": sum(
            row["common_valid_pixels"] == row["optical_valid_pixels"] for row in pairs
        ),
    }
    with tempfile.NamedTemporaryFile(mode="w", dir=output, delete=False) as temp:
        json.dump(report, temp, indent=2)
        temp.write("\n")
    Path(temp.name).replace(output / "coverage.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path("final-project/configs/bjorkdal.json"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    report = build_radar(args.site, args.output, config["patches"], args.workers)
    print(f"{report['usable_pairs']}/{len(report['pairs'])} pairs have usable windows.")


if __name__ == "__main__":
    main()
