"""Local browser demo for matched pairs of trained mine-expansion models."""

from __future__ import annotations

import argparse
import base64
import json
from dataclasses import replace
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import torch
from eurominenet_pilot.cache import sha256_file
from eurominenet_pilot.evaluation import MODELS, load_frozen_model, read_run_record
from eurominenet_pilot.input_comparison import INPUTS, RADAR_BAND, TEXTURE_BAND, glcm_contrast
from eurominenet_pilot.io import read_image_dataset
from eurominenet_pilot.models import SENTINEL2_BANDS
from eurominenet_pilot.reconstruction import (
    Scene,
    load_normalization,
    normalize_image,
    predict_scene,
)
from PIL import Image
from rasterio.errors import RasterioIOError
from rasterio.io import MemoryFile

HERE = Path(__file__).resolve().parent
DEFAULT_ARTIFACTS = HERE.parent / "artifacts" / "web-demo"
MAX_BYTES = 32 * 1024**2
MAX_PIXELS = 2_000_000
SAMPLE_YEARS = (2022, 2024)
BENCHMARK_EXAMPLE = "Bulgaria_3"
BENCHMARK_YEARS = (2022, 2023)
FULL_BANDS = (*SENTINEL2_BANDS, TEXTURE_BAND, RADAR_BAND)
VARIANTS = {
    "optical-radar": "Optical + radar",
    "optical": "Optical",
    "optical-texture": "Optical + texture",
    "optical-texture-radar": "Optical + texture + radar",
}
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}


def uploaded_raster(content: bytes, patch_size: int, allow_radar: bool = False):
    counts = (10, 11) if allow_radar else (len(SENTINEL2_BANDS),)
    try:
        with MemoryFile(content, ext=".tif") as memory, memory.open(driver="GTiff") as raster:
            if raster.driver != "GTiff" or raster.count not in counts or not raster.crs:
                requirement = "10 optical bands and an optional VH band" if allow_radar else "10 Sentinel-2 bands"
                raise ValueError(f"Choose a georeferenced GeoTIFF with {requirement}.")
            if min(raster.width, raster.height) < patch_size:
                raise ValueError(f"Each image must be at least {patch_size} × {patch_size} pixels.")
            if raster.width * raster.height > MAX_PIXELS:
                raise ValueError("Crop each image to at most 2 million pixels.")
            if any(np.dtype(dtype).kind not in "uif" for dtype in raster.dtypes):
                raise ValueError("GeoTIFF bands must contain real-valued image data.")
            image, valid, spec = read_image_dataset(raster)
            optical_valid = valid
            if raster.count == 11:
                optical_valid = np.all(raster.read_masks(list(range(1, 11))) > 0, axis=0)
                optical_valid &= np.all(np.isfinite(image[:10]), axis=0)
    except RasterioIOError as exc:
        raise ValueError("This GeoTIFF couldn’t be read.") from exc
    if not valid.any():
        raise ValueError("This image has no valid pixels.")
    return image, valid, spec, optical_valid


def rgb_image(image, valid):
    rgb = image[[2, 1, 0]].astype(np.float64)
    low, high = np.percentile(rgb[:, valid], (2, 98), axis=1)[:, :, None, None]
    rgb = np.where(valid, (rgb - low) / np.where(high > low, high - low, 1), 0)
    return np.moveaxis((rgb.clip(0, 1) * 255).astype(np.uint8), 0, -1).copy()


def png_data(rgb: np.ndarray) -> str:
    stream = BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


class Comparison:
    def __init__(self, manifest: Path, normalization: Path, seed: int):
        frozen = json.loads(manifest.read_text(encoding="utf-8"))
        if frozen.get("version") != 1 or seed not in frozen["matched_seeds"]:
            raise ValueError(f"No matched seed {seed} in the frozen evaluation manifest.")
        runs = [run for run in frozen["runs"] if run["seed"] == seed]
        if sorted(run["model"] for run in runs) != list(MODELS):
            raise ValueError("The manifest must contain both models for this seed.")
        site = frozen["site_config"]
        if tuple(site["imagery"]["bands"]) != SENTINEL2_BANDS:
            raise ValueError("The frozen band order differs from the models’ input order.")
        digest = sha256_file(normalization)
        if digest != frozen["normalization_sha256"]:
            raise ValueError("Normalization differs from the frozen manifest.")

        self.seed = seed
        self.mean, self.std = load_normalization(normalization, len(SENTINEL2_BANDS))
        self.patch_size = site["patches"]["size"]
        self.stride = site["patches"]["stride"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        options = frozen["training_config"]["optimization"]
        self.batch_size = options["batch_size"]
        self.mixed_precision = options["mixed_precision"]
        self.models = {}
        self.allow_radar = False
        self.variant = None
        for run in runs:
            directory = manifest.parent / run["run_dir"]
            expected = {key: value for key, value in run.items() if key != "run_dir"}
            if read_run_record(directory, frozen["training_config"], digest) != expected:
                raise ValueError(f"Run receipt differs from the frozen manifest: {directory}")
            model = load_frozen_model(directory, run).to(self.device)
            self.models[run["model"]] = (model, run["validation_threshold"])

    def features(self, image, optical_valid):
        if self.variant is None:
            return image
        channels = list(image[:len(SENTINEL2_BANDS)])
        for band in INPUTS[self.variant]:
            if band == TEXTURE_BAND:
                channels.append(glcm_contrast(image[SENTINEL2_BANDS.index("B11")], optical_valid, *self.bounds))
            elif len(image) == len(SENTINEL2_BANDS):
                raise ValueError("Both images must include Sentinel-1 VH in dB as band 11 for this configuration.")
            else:
                channels.append(image[-1])
        return np.stack(channels)

    def compare(self, first: bytes, second: bytes) -> dict:
        earlier, valid_a, grid_a, optical_valid_a = uploaded_raster(first, self.patch_size, self.allow_radar)
        later, valid_b, grid_b, optical_valid_b = uploaded_raster(second, self.patch_size, self.allow_radar)
        if replace(grid_a, count=grid_b.count) != grid_b:
            raise ValueError("Both images must share the same dimensions, CRS and pixel grid.")
        features_a = self.features(earlier, optical_valid_a)
        features_b = self.features(later, optical_valid_b)
        valid_a &= np.all(np.isfinite(features_a), axis=0)
        valid_b &= np.all(np.isfinite(features_b), axis=0)
        valid = valid_a & valid_b
        if not valid.any():
            raise ValueError("The images have no valid pixels in common.")

        scene = Scene(
            normalize_image(features_a, valid_a, self.mean, self.std),
            normalize_image(features_b, valid_b, self.mean, self.std),
            np.zeros(valid.shape, dtype=np.uint8),  # Uploaded images have no reference labels.
            valid,
            grid_a,
        )
        backdrop = rgb_image(later, optical_valid_b)
        backdrop[~valid] = (38, 44, 51)
        masks, outputs = {}, {}
        for name, (model, threshold) in self.models.items():
            prediction = predict_scene(
                model,
                scene,
                patch_size=self.patch_size,
                stride=self.stride,
                batch_size=self.batch_size,
                device=self.device,
                mixed_precision=self.mixed_precision,
            )
            mask = valid & (prediction.probability >= threshold)
            masks[name] = mask
            overlay = backdrop.copy()
            overlay[mask] = overlay[mask] * 0.25 + np.array([255, 175, 40]) * 0.75
            outputs[name] = {"overlay": png_data(overlay), "pixels": int(mask.sum())}
        return {
            "models": outputs,
            "valid_pixels": int(valid.sum()),
            "different_pixels": int(np.count_nonzero(masks["siamese"] ^ masks["early_fusion"])),
        }


class Benchmark:
    def __init__(self, root: Path):
        self.root = root
        frozen = json.loads((root / "evaluation/frozen-evaluation.json").read_text())
        split_path = root / "split.json"
        self.split = json.loads(split_path.read_text())
        self.normalization = root / "prepared/normalization.json"
        self.stats = json.loads(self.normalization.read_text())
        self.digest = sha256_file(self.normalization)
        if (sha256_file(split_path) != frozen["split_sha256"]
                or self.digest != frozen["normalization_sha256"]
                or self.stats["source_sites"] != self.split["sites"]["train"]
                or self.stats["source_years"] != self.split["years"]
                or self.stats["bands"] != list(FULL_BANDS)):
            raise ValueError("Benchmark split or normalization differs from the frozen evaluation.")
        stats = np.asarray([self.stats["mean"], self.stats["std"]], dtype=np.float64)
        if stats.shape != (2, len(FULL_BANDS)) or not np.isfinite(stats).all() or (stats[1] <= 0).any():
            raise ValueError("Invalid benchmark normalization statistics.")
        self.mean, self.std = stats[:, :, None, None]
        self.runs = {}
        for run in frozen["runs"]:
            variant, model, seed = (run[key] for key in ("variant", "model", "seed"))
            path = Path("runs") / variant / model / f"seed-{seed}"
            if (variant not in VARIANTS or model not in MODELS or seed not in self.split["seeds"]
                    or path.as_posix() != run["path"] or (variant, model, seed) in self.runs):
                raise ValueError("Unexpected run in the benchmark evaluation manifest.")
            directory = root / path
            checkpoint = directory / "best-validation-loss.pt"
            if checkpoint.is_file() and checkpoint.stat().st_size and (directory / "run.json").is_file():
                self.runs[variant, model, seed] = run
        self.configurations = [
            {"variant": variant, "label": label, "seeds": seeds}
            for variant, label in VARIANTS.items()
            if (seeds := [seed for seed in self.split["seeds"]
                          if all((variant, model, seed) in self.runs for model in MODELS)])
        ]
        if not self.configurations:
            raise ValueError("No matched benchmark checkpoints are available.")

    @lru_cache(maxsize=1)
    def comparison(self, variant: str, seed: int) -> Comparison:
        if not any(c["variant"] == variant and seed in c["seeds"] for c in self.configurations):
            raise ValueError("Choose an available benchmark input and seed.")
        return BenchmarkComparison(self, variant, seed)


class BenchmarkComparison(Comparison):
    def __init__(self, benchmark: Benchmark, variant: str, seed: int):
        self.variant = variant
        self.seed = seed
        self.allow_radar = True
        self.bounds = benchmark.stats["glcm_bounds"]
        bands = (*SENTINEL2_BANDS, *INPUTS[variant])
        indices = [FULL_BANDS.index(band) for band in bands]
        self.mean, self.std = benchmark.mean[indices], benchmark.std[indices]
        self.patch_size = benchmark.split["patch_size"]
        self.stride = benchmark.split["stride"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        for name in MODELS:
            run = benchmark.runs[variant, name, seed]
            directory = benchmark.root / run["path"]
            config = json.loads((directory / "run.json").read_text())["training_config"]
            if config["input_bands"] != list(bands):
                raise ValueError(f"Unexpected input bands for {name}.")
            expected = {key: value for key, value in run.items() if key not in ("path", "variant")}
            if read_run_record(directory, config, benchmark.digest) != expected:
                raise ValueError(f"Run receipt differs from the frozen manifest: {directory}")
            options = config["optimization"]
            self.batch_size = options["batch_size"]
            self.mixed_precision = options["mixed_precision"]
            self.models[name] = (load_frozen_model(directory, run).to(self.device), run["validation_threshold"])


def example_bytes(optical_path: Path, radar_path: Path) -> bytes:
    import rasterio

    with rasterio.open(optical_path) as optical, rasterio.open(radar_path) as radar:
        image, valid, _ = read_image_dataset(optical)
        if (optical.crs, optical.transform, optical.shape) != (radar.crs, radar.transform, radar.shape):
            raise ValueError("Example radar and optical grids differ.")
        profile = {**optical.profile, "count": 11, "dtype": "float32", "nodata": None, "compress": "deflate"}
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), MemoryFile() as memory:
            with memory.open(**profile) as combined:
                combined.write(np.concatenate((image, radar.read(1)[None])).astype(np.float32))
                combined.write_mask(valid)
            return memory.read()


def handler_for(comparison: Comparison | None, site: Path, benchmark: Benchmark | None = None):
    years = BENCHMARK_YEARS if benchmark else SAMPLE_YEARS
    if benchmark:
        site = benchmark.root / "data" / BENCHMARK_EXAMPLE
    examples = {f"/api/example/{year}": site / "image" / f"Year{year}.tif" for year in years}
    radar_examples = {f"/api/example/{year}": site / "radar" / f"Year{year}.tif" for year in years}
    has_example = all(path.is_file() for path in examples.values()) and (
        not benchmark or all(path.is_file() for path in radar_examples.values())
    )

    class Handler(BaseHTTPRequestHandler):
        timeout = 45

        def send_data(self, status: int, mime: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status: int, response: dict) -> None:
            self.send_data(status, "application/json", json.dumps(response).encode())

        def do_GET(self) -> None:
            if self.path in STATIC:
                name, mime = STATIC[self.path]
                self.send_data(200, mime, (HERE / name).read_bytes())
            elif self.path == "/api/settings":
                self.send_json(200, {
                    "seed": comparison.seed if comparison else None,
                    "configurations": benchmark.configurations if benchmark else [],
                    "example": has_example,
                    "years": years,
                    "example_name": "Bulgaria 3" if benchmark else "Björkdal",
                })
            elif has_example and self.path in examples:
                data = (example_bytes(examples[self.path], radar_examples[self.path]) if benchmark
                        else examples[self.path].read_bytes())
                self.send_data(200, "image/tiff", data)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            request = urlsplit(self.path)
            if request.path not in ("/api/preview", "/api/compare"):
                self.send_error(404)
                return
            if self.headers.get("Content-Type") != "application/octet-stream":
                self.send_json(415, {"error": "Expected GeoTIFF files."})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                first_size = int(self.headers.get("X-Earlier-Bytes", "0"))
                lengths = [size] if request.path == "/api/preview" else [first_size, size - first_size]
                if any(not 0 < length <= MAX_BYTES for length in lengths):
                    self.send_json(413, {"error": "Each GeoTIFF must be between 1 byte and 32 MiB."})
                    return
                images = [self.rfile.read(length) for length in lengths]
                if any(len(data) != length for data, length in zip(images, lengths, strict=True)):
                    raise ValueError("The image upload was incomplete.")
                if request.path == "/api/preview":
                    patch_size = benchmark.split["patch_size"] if benchmark else comparison.patch_size
                    image, valid, _, _ = uploaded_raster(images[0], patch_size, benchmark is not None)
                    result = {"image": png_data(rgb_image(image, valid))}
                else:
                    selected = comparison
                    if benchmark:
                        query = parse_qs(request.query)
                        default = benchmark.configurations[0]
                        variant = query.get("variant", [default["variant"]])[0]
                        seed = int(query.get("seed", [default["seeds"][0]])[0])
                        selected = benchmark.comparison(variant, seed)
                    result = selected.compare(*images)
            except (ValueError, TimeoutError) as exc:
                self.send_json(400, {"error": str(exc)})
                return
            except (OSError, RuntimeError, KeyError) as exc:
                self.log_error("Model comparison failed: %s", exc)
                self.send_json(500, {"error": "The server couldn’t load or run the selected checkpoints."})
                return
            self.send_json(200, result)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Björkdal pilot evaluation manifest")
    parser.add_argument("--normalization", type=Path, default=DEFAULT_ARTIFACTS / "normalization.json")
    parser.add_argument("--site", type=Path, default=DEFAULT_ARTIFACTS / "Sweden_7")
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument("--benchmark", type=Path, help="Whole-mine benchmark directory")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        default = DEFAULT_ARTIFACTS / "whole-mine"
        root = args.benchmark
        if root is None and args.manifest is None and (default / "evaluation/frozen-evaluation.json").is_file():
            root = default
        benchmark = Benchmark(root) if root else None
        comparison = None if benchmark else Comparison(
            args.manifest or DEFAULT_ARTIFACTS / "evaluation/frozen.json", args.normalization, args.seed,
        )
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Couldn’t load model artifacts: {exc}\n")
    with HTTPServer(("127.0.0.1", args.port), handler_for(comparison, args.site, benchmark)) as http:
        label = "Whole-mine benchmark" if benchmark else f"Björkdal demo · seed {args.seed}"
        print(f"{label} · http://127.0.0.1:{http.server_port}/", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
