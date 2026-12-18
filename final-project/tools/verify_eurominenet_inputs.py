"""Verify matched EuroMineNet inputs and freeze a mine-level benchmark split."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import numpy as np
import rasterio
from audit_eurominenet import CATALOG, MIN_OVERPASSES, YEARS, get, inventory, read_member
from eurominenet_pilot.input_comparison import glcm_contrast
from eurominenet_pilot.io import read_image_dataset
from eurominenet_pilot.radar import _aligned_power, _composite
from eurominenet_pilot.tiling import generate_windows
from rasterio.errors import RasterioError

MAX_OVERPASSES = 6
PATCH_SIZE = 128
STRIDE = 64
VALID_FRACTION = 0.8
SEEDS = (173, 317, 911)


def _write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def _items(year, bounds, track):
    params = {
        "collections": "sentinel-1-rtc",
        "bbox": ",".join(f"{value:.7f}" for value in bounds),
        "datetime": f"{year}-06-01T00:00:00Z/{year}-09-30T23:59:59Z",
        "limit": 500,
    }
    url = f"{CATALOG}?{urlencode(params)}"
    overpasses = defaultdict(list)
    while url:
        _, _, body = get(url)
        page = json.loads(body)
        for item in page["features"]:
            p = item["properties"]
            if (
                p.get("sat:orbit_state") == track["direction"]
                and p.get("sat:relative_orbit") == track["track"]
                and p.get("sar:instrument_mode") == "IW"
                and set(p.get("sar:polarizations", ())) == {"VV", "VH"}
                and "vh" in item.get("assets", {})
            ):
                overpasses[p["platform"], p["sat:absolute_orbit"]].append(item)
        url = next((link["href"] for link in page["links"] if link["rel"] == "next"), None)
    groups = sorted(overpasses.values(), key=lambda group: min(
        item["properties"]["datetime"] for item in group
    ))
    return [groups[i] for i in np.linspace(
        0, len(groups) - 1, min(MAX_OVERPASSES, len(groups)), dtype=int
    )]


def _account(url):
    parts = urlsplit(url)
    return parts.hostname.split(".")[0], parts.path.split("/")[1]


def _vh(groups, grid, tokens):
    if len(groups) < MIN_OVERPASSES:
        raise ValueError("Not enough Sentinel-1 overpasses on the selected track.")
    for account in {
        _account(item["assets"]["vh"]["href"]) for group in groups for item in group
    } - tokens.keys():
        token_url = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{'/'.join(account)}"
        tokens[account] = json.loads(get(token_url)[2])["token"]

    def read_group(group):
        mosaic = np.full((grid["height"], grid["width"]), np.nan, dtype=np.float32)
        used, failed = [], []
        for item in sorted(group, key=lambda scene: scene["id"]):
            url = item["assets"]["vh"]["href"]
            try:
                aligned = _aligned_power(f"{url}?{tokens[_account(url)]}", grid)
            except RasterioError:
                failed.append(item["id"])
                continue
            used.append(item["id"])
            np.copyto(mosaic, aligned, where=~np.isfinite(mosaic))
        return mosaic, used, failed

    with ThreadPoolExecutor(max_workers=3) as pool:
        observed = list(pool.map(read_group, groups))
    powers = [power for power, used, _ in observed if used and np.isfinite(power).any()]
    if len(powers) < MIN_OVERPASSES:
        raise RuntimeError("Fewer than three readable radar overpasses intersect the optical grid.")
    vh, counts = _composite(powers)
    return vh, counts, [used for _, used, _ in observed if used], [
        item for _, _, failed in observed for item in failed
    ]


def _stage_member(item, path):
    if not path.exists():
        data = read_member(item)
        temporary = path.with_suffix(".part")
        temporary.write_bytes(data)
        temporary.replace(path)


def _annual(site_dir, members, catalog, year, track, reference, tokens):
    radar = site_dir / "radar" / f"Year{year}.tif"
    receipt = radar.with_suffix(".json")
    for kind in ("image", "label"):
        target = site_dir / kind / f"Year{year}.tif"
        _stage_member(members[kind, year], target)
    with rasterio.open(site_dir / "image" / f"Year{year}.tif") as image:
        grid = {key: getattr(image, key) for key in ("crs", "transform", "width", "height")}
        if image.count != 10 or grid != reference:
            raise ValueError(f"{year}: optical imagery has a different band count or grid.")
        channels, optical_valid, _ = read_image_dataset(image)
        # Texture validity depends on support, independently of the quantization bounds.
        texture_valid = np.isfinite(glcm_contrast(channels[8], optical_valid, 0.0, 1.0))
    with rasterio.open(site_dir / "label" / f"Year{year}.tif") as mask:
        if mask.count != 1 or mask.shape != optical_valid.shape:
            raise ValueError(f"{year}: reference mask shape does not match the optical grid.")
        if (mask.crs or not mask.transform.is_identity) and (
            mask.crs != grid["crs"] or mask.transform != grid["transform"]
        ):
            raise ValueError(f"{year}: reference mask projection does not match the optical grid.")
        if not np.isin(mask.read(1), (0, 255)).all():
            raise ValueError(f"{year}: reference mask contains unexpected label codes.")
    if not receipt.exists() or not radar.exists():
        groups = _items(year, catalog["bounds"], track)
        vh, counts, used_items, unreadable_items = _vh(groups, grid, tokens)
        if not np.isfinite(vh).any() or np.ptp(vh[np.isfinite(vh)]) == 0:
            raise ValueError(f"{year}: no usable VH contrast on the optical grid.")
        temporary = radar.with_suffix(".part")
        with rasterio.open(
            temporary, "w", **grid, driver="GTiff", count=2, dtype="float32",
            nodata=np.nan, compress="deflate", predictor=3,
        ) as dst:
            dst.write(vh, 1)
            dst.write(counts.astype(np.float32), 2)
            dst.update_tags(year=year, relative_orbit=track["track"], orbit_state=track["direction"])
        temporary.replace(radar)
        _write_json(receipt, {
            "items": used_items,
            "unreadable_items": unreadable_items,
            "sha256": hashlib.sha256(radar.read_bytes()).hexdigest(),
        })
    with rasterio.open(radar) as src:
        values = src.read(1)
    return optical_valid & texture_valid & np.isfinite(values)


def verify_site(catalog, members, output):
    site = catalog["site"]
    track = catalog["tracks"][0]
    site_dir = output / "data" / site
    for kind in ("image", "label", "radar"):
        (site_dir / kind).mkdir(parents=True, exist_ok=True)
    _stage_member(members["image", YEARS[0]], site_dir / "image" / f"Year{YEARS[0]}.tif")
    with rasterio.open(site_dir / "image" / f"Year{YEARS[0]}.tif") as src:
        reference = {key: getattr(src, key) for key in ("crs", "transform", "width", "height")}
    tokens = {}
    previous = None
    pairs = []
    for year in YEARS:
        valid = _annual(site_dir, members, catalog, year, track, reference, tokens)
        if previous is not None:
            common = previous & valid
            windows = generate_windows(*common.shape, PATCH_SIZE, STRIDE)
            usable = sum(
                common[w.row:w.row + w.height, w.col:w.col + w.width].mean() >= VALID_FRACTION
                for w in windows
            )
            pairs.append({
                "earlier": year - 1, "later": year, "usable_windows": int(usable),
                "common_valid_pixels": int(common.sum()),
                "valid_mask_sha256": hashlib.sha256(common.tobytes()).hexdigest(),
            })
            if not usable:
                raise ValueError(f"{year - 1}–{year}: no windows with 80% matched valid pixels.")
        previous = valid
    return {
        "site": site, "status": "pixel_verified", "bounds": catalog["bounds"], "pairs": pairs,
        "track": {"direction": track["direction"], "relative_orbit": track["track"]},
    }


def rank(site):
    return hashlib.sha256(f"{SEEDS[0]}:{site}".encode()).hexdigest()


def _intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def cohort(catalog, previous_sites):
    prior = {site: row["bounds"] for site, row in catalog.items() if site in previous_sites and "bounds" in row}
    usable = [row for site, row in catalog.items() if
              site != "Sweden_7" and row.get("tracks")
              and row["tracks"][0]["consecutive_candidate_pairs"] == len(YEARS) - 1]
    # Round robin by country. This is independent of class labels and model scores.
    countries = defaultdict(list)
    for row in sorted(usable, key=lambda row: rank(row["site"])):
        countries[row["site"].split("_")[0]].append(row)
    groups = sorted(countries.values(), key=lambda rows: rank(rows[0]["site"]))
    for index in range(max((len(rows) for rows in groups), default=0)):
        for rows in groups:
            if index < len(rows):
                row = rows[index]
                row["fresh_test_candidate"] = (
                    row["site"] not in previous_sites
                    and not any(_intersects(row["bounds"], box) for box in prior.values())
                )
                yield row


def freeze(rows, output, sizes):
    picked = []
    for row in rows:
        if row["status"] != "pixel_verified":
            continue
        if any(_intersects(row["bounds"], other["bounds"]) for other in picked):
            continue
        picked.append(row)
    train_count, val_count, test_count = sizes
    fresh = [row for row in picked if row["fresh_test_candidate"]]
    if len(picked) < sum(sizes) or len(fresh) < test_count:
        return None
    test = fresh[:test_count]
    rest = [row for row in picked if row not in test]
    splits = {"train": rest[val_count:val_count + train_count], "validation": rest[:val_count], "test": test}
    plan = {
        "dataset": "EuroMineNet DOI 10.14278/rodare.4656",
        "selection_seed": SEEDS[0],
        "seeds": list(SEEDS),
        "models": ["early_fusion", "siamese"],
        "input_configurations": ["optical", "optical-texture", "optical-radar", "optical-texture-radar"],
        "years": list(YEARS),
        "paired_years": "consecutive",
        "patch_size": PATCH_SIZE,
        "stride": STRIDE,
        "minimum_valid_patch_fraction": VALID_FRACTION,
        "radar": {"season": "June–September", "minimum_overpasses_per_pixel": MIN_OVERPASSES,
                  "maximum_evenly_spaced_overpasses_per_year": MAX_OVERPASSES},
        "sites": {split: [row["site"] for row in sites] for split, sites in splits.items()},
        "coverage": {row["site"]: row for sites in splits.values() for row in sites},
    }
    path = output / "split.json"
    with path.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous-split", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--sizes", nargs=3, type=int, default=(21, 4, 5))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--freeze-verified", action="store_true")
    args = parser.parse_args()
    if any(size < 1 for size in args.sizes):
        parser.error("split sizes must all be positive")
    reports = args.output / "coverage"
    reports.mkdir(parents=True, exist_ok=True)
    split_path = args.output / "split.json"
    if split_path.exists():
        print(f"Frozen split already exists at {split_path}.", flush=True)
        return

    catalog = {}
    for path in sorted(args.catalog.glob("*.json")):
        row = json.loads(path.read_text())
        catalog[row["site"]] = row
    previous = json.loads(args.previous_split.read_text())["sites"]
    previous_sites = {site for split in previous.values() for site in split}
    candidates = list(cohort(catalog, previous_sites))[:args.limit]
    if not candidates:
        parser.error("No catalog candidates are available.")
    if args.freeze_verified:
        rows = []
        for candidate in candidates:
            receipt = reports / f"{candidate['site']}.json"
            if receipt.exists():
                row = json.loads(receipt.read_text())
                row["fresh_test_candidate"] = candidate["fresh_test_candidate"]
                rows.append(row)
        plan = freeze(rows, args.output, args.sizes)
        if plan:
            print(f"Frozen split: {plan['sites']}", flush=True)
        else:
            print(f"Verified {len(rows)} mines; requested split is not yet feasible.", flush=True)
        return
    members = inventory()
    errors = args.output / "audit-errors"
    errors.mkdir(exist_ok=True)
    print(f"Pixel-checking up to {len(candidates)} candidates", flush=True)
    executor = ThreadPoolExecutor(max_workers=args.workers)
    remaining = iter(enumerate(candidates))
    pending = {}
    outcomes = {}
    verified = []
    cursor = 0

    def submit_next():
        for index, candidate in remaining:
            site = candidate["site"]
            target = reports / f"{site}.json"
            if target.exists():
                row = json.loads(target.read_text())
                row["fresh_test_candidate"] = candidate["fresh_test_candidate"]
                outcomes[index] = row
            else:
                future = executor.submit(verify_site, candidate, members[site], args.output)
                pending[future] = index
                return

    try:
        for _ in range(args.workers):
            submit_next()
        while pending or cursor in outcomes:
            while cursor in outcomes:
                result = outcomes.pop(cursor)
                if result:
                    verified.append(result)
                cursor += 1
            plan = freeze(verified, args.output, args.sizes)
            if plan:
                print(f"Frozen split: {plan['sites']}", flush=True)
                return
            if not pending:
                break
            complete, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in complete:
                index = pending.pop(future)
                candidate = candidates[index]
                site = candidate["site"]
                try:
                    result = future.result()
                except (ValueError, OSError, RasterioError, RuntimeError) as error:
                    print(f"{site}: {error}", flush=True)
                    _write_json(errors / f"{site}.json", {"site": site, "reason": str(error)})
                    outcomes[index] = None
                else:
                    result["fresh_test_candidate"] = candidate["fresh_test_candidate"]
                    _write_json(reports / f"{site}.json", result)
                    (errors / f"{site}.json").unlink(missing_ok=True)
                    outcomes[index] = result
                    print(f"{site}: {len(result['pairs'])} usable matched pairs", flush=True)
            for _ in range(args.workers - len(pending)):
                submit_next()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    print(f"Verified {len(verified)} mines; requested split is not yet feasible.", flush=True)


if __name__ == "__main__":
    main()
