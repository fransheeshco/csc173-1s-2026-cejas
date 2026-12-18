"""GeoTIFF discovery, loading, and alignment validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class RasterSpec:
    width: int
    height: int
    count: int
    crs: str | None
    transform: tuple[float, ...]


def _rasterio() -> Any:
    try:
        import rasterio
    except ImportError as exc:  # pragma: no cover - exercised in a minimal environment
        raise RuntimeError("rasterio is required for GeoTIFF operations") from exc
    return rasterio


def annual_paths(site_root: Path, year: int) -> tuple[Path, Path]:
    return site_root / "image" / f"Year{year}.tif", site_root / "label" / f"Year{year}.tif"


def read_image(path: Path) -> tuple[NDArray[np.generic], NDArray[np.bool_], RasterSpec]:
    rasterio = _rasterio()
    with rasterio.open(path) as src:
        return read_image_dataset(src)


def read_image_dataset(src: Any) -> tuple[NDArray[np.generic], NDArray[np.bool_], RasterSpec]:
    data = src.read()
    valid = np.all(src.read_masks() > 0, axis=0)
    spec = RasterSpec(
        width=src.width,
        height=src.height,
        count=src.count,
        crs=str(src.crs) if src.crs else None,
        transform=tuple(src.transform),
    )
    valid &= np.all(np.isfinite(data), axis=0)
    return data, valid, spec


def read_label(path: Path) -> tuple[NDArray[np.generic], RasterSpec]:
    rasterio = _rasterio()
    with rasterio.open(path) as src:
        if src.count != 1:
            raise ValueError(f"label must have one band: {path}")
        data = src.read(1)
        spec = RasterSpec(
            width=src.width,
            height=src.height,
            count=src.count,
            crs=str(src.crs) if src.crs else None,
            transform=tuple(src.transform),
        )
    return data, spec


def _identity_transform() -> tuple[float, ...]:
    return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


def _label_alignment(image_spec: RasterSpec, label_spec: RasterSpec, year: int) -> str:
    """Validate georeferencing when present, otherwise accept paired pixel alignment.

    EuroMineNet label TIFFs can omit CRS and transform metadata while retaining the same raster
    dimensions and pixel ordering as their paired images. A label with any explicit spatial
    metadata must match the image exactly; a fully ungeoreferenced label is accepted only by the
    benchmark's paired-file contract and matching dimensions.
    """
    label_has_spatial_metadata = (
        label_spec.crs is not None or label_spec.transform != _identity_transform()
    )
    if not label_has_spatial_metadata:
        return "paired_pixel_grid_without_label_georeferencing"
    if image_spec.crs != label_spec.crs or image_spec.transform != label_spec.transform:
        raise ValueError(f"image/label georeferencing differs for {year}")
    return "explicit_georeferencing_match"


def read_annual(
    site_root: Path, year: int, bands: int = 10
) -> tuple[NDArray[np.generic], NDArray[np.bool_], NDArray[np.generic], RasterSpec, str]:
    image_path, label_path = annual_paths(site_root, year)
    image, valid, image_spec = read_image(image_path)
    label, label_spec = read_label(label_path)
    if image_spec.count != bands:
        raise ValueError(f"{image_path} has {image_spec.count} bands; expected {bands}")
    if image.shape[1:] != label.shape:
        raise ValueError(f"image/label dimensions differ for {year}")
    label_alignment = _label_alignment(image_spec, label_spec, year)
    if not np.isin(label, (0, 1, 255)).all():
        raise ValueError(f"unexpected label values for {year}: {np.unique(label)}")
    return image, valid, label, image_spec, label_alignment


def validate_site(
    site_root: Path, years: range = range(2015, 2025), bands: int = 10
) -> dict[str, Any]:
    missing: list[str] = []
    records: list[dict[str, Any]] = []
    reference: RasterSpec | None = None
    for year in years:
        image_path, label_path = annual_paths(site_root, year)
        year_missing = False
        for path in (image_path, label_path):
            if not path.is_file():
                missing.append(str(path))
                year_missing = True
        if year_missing:
            continue
        _, valid, label, image_spec, label_alignment = read_annual(site_root, year, bands)
        if reference is None:
            reference = image_spec
        elif image_spec != reference:
            raise ValueError(f"annual image is not co-registered with {years[0]}: {image_path}")
        unique_labels = sorted(int(value) for value in np.unique(label))
        records.append(
            {
                "year": year,
                "image": str(image_path),
                "label": str(label_path),
                "valid_fraction": float(valid.mean()),
                "label_values": unique_labels,
                "label_alignment": label_alignment,
            }
        )
    if missing:
        raise FileNotFoundError("missing annual files:\n" + "\n".join(missing))
    assert reference is not None
    return {"site_root": str(site_root), "raster": asdict(reference), "years": records}
