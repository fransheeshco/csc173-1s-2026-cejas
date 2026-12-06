"""Evidence-producing spatial ranking for anonymous EuroMineNet site folders."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rasterio.warp import transform_bounds

from .io import _rasterio


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(delta_phi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    )
    return radius_km * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def discover_site_roots(dataset_root: Path, country_prefix: str = "Sweden_") -> list[Path]:
    """Find site folders from their 2015 image, allowing one or more archive wrapper folders."""
    roots: set[Path] = set()
    for image_path in dataset_root.rglob("image/Year2015.tif"):
        site_root = image_path.parent.parent
        if site_root.name.startswith(country_prefix):
            roots.add(site_root)
    return sorted(roots, key=lambda path: path.name)


def rank_site_candidates(
    dataset_root: Path,
    *,
    latitude: float,
    longitude: float,
    coordinate_source: str,
    country_prefix: str = "Sweden_",
) -> dict[str, Any]:
    """Rank candidate rasters against a cited WGS84 reference point.

    A unique containing raster is only a spatial match. Human visual confirmation is still required
    before the configuration's site_directory may be changed.
    """
    if not -90 <= latitude <= 90:
        raise ValueError("latitude must be between -90 and 90")
    if not -180 <= longitude <= 180:
        raise ValueError("longitude must be between -180 and 180")
    if not coordinate_source.strip():
        raise ValueError("coordinate_source must identify the authoritative reference")

    rasterio = _rasterio()
    candidates: list[dict[str, Any]] = []
    for site_root in discover_site_roots(dataset_root, country_prefix):
        image_path = site_root / "image" / "Year2015.tif"
        with rasterio.open(image_path) as src:
            if src.crs is None:
                raise ValueError(f"candidate raster has no CRS: {image_path}")
            west, south, east, north = transform_bounds(
                src.crs, "EPSG:4326", *src.bounds, densify_pts=21
            )
            center_lat = (south + north) / 2
            center_lon = (west + east) / 2
            contains = west <= longitude <= east and south <= latitude <= north
            candidates.append(
                {
                    "site_directory": site_root.name,
                    "site_root": str(site_root.resolve()),
                    "reference_image": str(image_path.resolve()),
                    "source_crs": str(src.crs),
                    "source_width": src.width,
                    "source_height": src.height,
                    "bounds_wgs84": {
                        "west": west,
                        "south": south,
                        "east": east,
                        "north": north,
                    },
                    "centroid_wgs84": {"latitude": center_lat, "longitude": center_lon},
                    "contains_reference_point": contains,
                    "centroid_distance_km": haversine_km(
                        latitude, longitude, center_lat, center_lon
                    ),
                }
            )
    candidates.sort(
        key=lambda item: (not item["contains_reference_point"], item["centroid_distance_km"])
    )
    containing = [item for item in candidates if item["contains_reference_point"]]
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(dataset_root.resolve()),
        "country_prefix": country_prefix,
        "reference_point_wgs84": {"latitude": latitude, "longitude": longitude},
        "coordinate_source": coordinate_source,
        "candidate_count": len(candidates),
        "spatial_match_status": (
            "unique_containing_raster"
            if len(containing) == 1
            else "ambiguous_containing_rasters"
            if len(containing) > 1
            else "no_containing_raster"
        ),
        "unique_spatial_match": containing[0]["site_directory"] if len(containing) == 1 else None,
        "requires_visual_confirmation": True,
        "candidates": candidates,
    }
