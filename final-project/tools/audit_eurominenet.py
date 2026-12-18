"""Inventory EuroMineNet archive members and check Sentinel-1 catalog coverage."""

from __future__ import annotations

import argparse
import io
import json
import re
import struct
import time
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import rasterio
from rasterio.warp import transform_bounds

ARCHIVE = "https://rodare.hzdr.de/record/4656/files/EuroMineNet.zip?download=1"
ARCHIVE_BYTES = 18_378_458_649
CATALOG = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
YEARS = tuple(range(2017, 2025))
MIN_OVERPASSES = 3


def get(request):
    for attempt in range(3):
        try:
            with urlopen(request, timeout=35) as response:
                return response.status, response.headers, response.read()
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
        except (URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


def archive_range(first, last):
    request = Request(ARCHIVE, headers={"Range": f"bytes={first}-{last}"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=35) as response:
                expected = f"bytes {first}-{last}/{ARCHIVE_BYTES}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("Publisher response did not match the requested archive range.")
                payload = response.read(last - first + 2)
                if len(payload) != last - first + 1:
                    raise ValueError("Publisher response returned an incomplete archive range.")
                return payload
        except (URLError, OSError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


class ArchiveIndex(io.RawIOBase):
    """Expose the archive directory to zipfile using only its final megabyte."""

    def __init__(self, tail):
        self.tail = tail
        self.position = 0

    def seek(self, offset, whence=0):
        self.position = (0, self.position, ARCHIVE_BYTES)[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        start = self.position - (ARCHIVE_BYTES - len(self.tail))
        if start < 0:
            raise ValueError("The ZIP directory extends past the downloaded tail.")
        payload = self.tail[start:] if size < 0 else self.tail[start:start + size]
        self.position += len(payload)
        return payload

    def seekable(self):
        return True


def inventory():
    index = ArchiveIndex(archive_range(ARCHIVE_BYTES - 1024**2, ARCHIVE_BYTES - 1))
    members = defaultdict(dict)
    with zipfile.ZipFile(index) as archive:
        for item in archive.infolist():
            parts = item.filename.split("/")
            if len(parts) != 4 or parts[0] != "EuroMineNet" or parts[2] not in {"image", "label"}:
                continue
            year = re.fullmatch(r"Year([0-9]{4})\.tif", parts[3])
            if year:
                members[parts[1]][parts[2], int(year[1])] = item
    return members


def read_member(item):
    end = item.header_offset + item.compress_size + 4095
    data = archive_range(item.header_offset, min(end, ARCHIVE_BYTES - 1))
    if data[:4] != b"PK\x03\x04":
        raise ValueError(f"Invalid ZIP member header: {item.filename}")
    path_size, extra_size = struct.unpack_from("<HH", data, 26)
    start = 30 + path_size + extra_size
    raw = data[start:start + item.compress_size]
    if item.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(raw, -15)
    elif item.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"Unsupported ZIP compression: {item.filename}")
    if len(raw) != item.file_size or zlib.crc32(raw) != item.CRC:
        raise ValueError(f"ZIP member checksum failed: {item.filename}")
    return raw


def bounds_for(members):
    item = members["image", YEARS[0]]
    end = item.header_offset + min(item.compress_size, 128 * 1024) + 1023
    data = archive_range(item.header_offset, end)
    if data[:4] != b"PK\x03\x04":
        raise ValueError(f"Invalid ZIP member header: {item.filename}")
    path_size, extra_size = struct.unpack_from("<HH", data, 26)
    start = 30 + path_size + extra_size
    raw = data[start:start + min(item.compress_size, 128 * 1024)]
    if item.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompressobj(-15).decompress(raw)
    with rasterio.MemoryFile(raw) as memory, memory.open() as src:
        return transform_bounds(src.crs, "EPSG:4326", *src.bounds)


def find_overpasses(bounds):
    params = {
        "collections": "sentinel-1-rtc",
        "bbox": ",".join(f"{v:.7f}" for v in bounds),
        "datetime": f"{YEARS[0]}-06-01T00:00:00Z/{YEARS[-1]}-09-30T23:59:59Z",
        "limit": 500,
        "fields": (
            "id,properties.datetime,properties.platform,properties.sat:orbit_state,"
            "properties.sat:relative_orbit,properties.sat:absolute_orbit,"
            "properties.sar:instrument_mode,properties.sar:polarizations,assets.vh,-geometry"
        ),
    }
    url = f"{CATALOG}?{urlencode(params)}"
    overpasses = defaultdict(lambda: defaultdict(set))
    while url:
        _, _, body = get(url)
        page = json.loads(body)
        for item in page["features"]:
            props = item["properties"]
            year, month = map(int, props["datetime"][:7].split("-"))
            if (
                year in YEARS and 6 <= month <= 9
                and props.get("sar:instrument_mode") == "IW"
                and set(props.get("sar:polarizations", ())) == {"VV", "VH"}
                and "vh" in item.get("assets", {})
            ):
                key = props["sat:orbit_state"], props["sat:relative_orbit"]
                overpasses[key][year].add((props["platform"], props["sat:absolute_orbit"]))
        url = next((link["href"] for link in page["links"] if link["rel"] == "next"), None)
    tracks = []
    for (direction, track), by_year in overpasses.items():
        counts = {str(year): len(by_year[year]) for year in YEARS}
        usable = [year for year in YEARS if counts[str(year)] >= MIN_OVERPASSES]
        pairs = sum(year - 1 in usable for year in usable)
        tracks.append({
            "direction": direction,
            "track": track,
            "catalog_overpasses": counts,
            "consecutive_candidate_pairs": pairs,
            "minimum_annual_overpasses": min(counts.values()),
        })
    return sorted(tracks, key=lambda t: (
        -t["consecutive_candidate_pairs"], -t["minimum_annual_overpasses"],
        -sum(t["catalog_overpasses"].values()), t["direction"], t["track"],
    ))


def audit_one(site, members, known_bounds):
    missing = [(kind, year) for kind in ("image", "label") for year in YEARS
               if (kind, year) not in members]
    if missing:
        return {"site": site, "status": "archive_incomplete", "missing": missing}
    bounds = known_bounds.get(site) or bounds_for(members)
    tracks = find_overpasses(bounds)
    return {"site": site, "status": "catalog_screened", "bounds": bounds, "tracks": tracks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--known-bounds", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--site", action="append")
    args = parser.parse_args()
    known = json.loads(args.known_bounds.read_text())["bounds"] if args.known_bounds else {}
    sites = inventory()
    args.out.mkdir(parents=True, exist_ok=True)
    requested = sorted(set(args.site or sites))
    print(f"{len(sites)} mines in the archive; screening {len(requested)}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        work = {
            pool.submit(audit_one, site, sites[site], known): site for site in requested
            if not (args.out / f"{site}.json").exists()
        }
        for task in as_completed(work):
            site = work[task]
            try:
                result = task.result()
            except (ValueError, KeyError, OSError, rasterio.errors.RasterioError) as error:
                print(f"{site}: {error}", flush=True)
                continue
            (args.out / f"{site}.json").write_text(json.dumps(result, indent=2) + "\n")
            tracks = result.get("tracks", [])
            pairs = tracks[0]["consecutive_candidate_pairs"] if tracks else 0
            print(f"{site}: {pairs} of {len(YEARS) - 1} candidate pairs", flush=True)


if __name__ == "__main__":
    main()
