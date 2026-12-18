"""Dense prediction on the original raster grid."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from .io import RasterSpec, read_annual
from .splits import YearPair
from .targets import expansion_mask
from .tiling import generate_windows


@dataclass(frozen=True)
class Scene:
    earlier: NDArray[np.float32]
    later: NDArray[np.float32]
    target: NDArray[np.uint8]
    valid: NDArray[np.bool_]
    raster: RasterSpec
    stable: NDArray[np.bool_] | None = None


@dataclass(frozen=True)
class DensePrediction:
    probability: NDArray[np.float64]
    elapsed_seconds: float
    windows: int
    peak_gpu_memory_bytes: int | None


def load_normalization(path: Path, bands: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    stats = json.loads(path.read_text(encoding="utf-8"))
    if stats["source_years"] != list(range(2015, 2022)):
        raise ValueError("normalization must come from 2015–2021 training imagery")
    mean = np.asarray(stats["mean"], dtype=np.float64)
    std = np.asarray(stats["std"], dtype=np.float64)
    if mean.shape != (bands,) or std.shape != (bands,):
        raise ValueError("normalization must have one mean and standard deviation per band")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("normalization must have finite means and positive standard deviations")
    return mean[:, None, None], std[:, None, None]


def load_scene(
    site_root: Path,
    pair: YearPair,
    mean: NDArray[np.float64],
    std: NDArray[np.float64],
    *,
    allow_test: bool = False,
) -> Scene:
    if pair.year_b >= 2023 and not allow_test:
        raise PermissionError("held-out scenes require explicit final evaluation")
    earlier, valid_a, label_a, spec_a, _ = read_annual(site_root, pair.year_a, len(mean))
    later, valid_b, label_b, spec_b, _ = read_annual(site_root, pair.year_b, len(mean))
    if spec_a != spec_b:
        raise ValueError(f"annual images are not co-registered for {pair.year_a}–{pair.year_b}")

    return Scene(
        normalize_image(earlier, valid_a, mean, std),
        normalize_image(later, valid_b, mean, std),
        expansion_mask(label_a, label_b),
        valid_a & valid_b,
        spec_a,
        stable=(label_a != 0) == (label_b != 0),
    )


def normalize_image(
    image: NDArray[np.generic],
    valid: NDArray[np.bool_],
    mean: NDArray[np.float64],
    std: NDArray[np.float64],
) -> NDArray[np.float32]:
    # Unavailable observations take their band mean before convolution.
    return np.where(valid, (image - mean) / std, 0).astype(np.float32)


@torch.inference_mode()
def predict_scene(
    model: nn.Module,
    scene: Scene,
    *,
    patch_size: int,
    stride: int,
    batch_size: int,
    device: torch.device,
    mixed_precision: bool,
) -> DensePrediction:
    """Average per-window probabilities and retain exactly one output per scene pixel."""
    if not 0 < stride <= patch_size or batch_size < 1:
        raise ValueError("dense evaluation requires 0 < stride <= patch size and batch size >= 1")
    shape = scene.valid.shape
    windows = generate_windows(*shape, patch_size, stride)
    totals = np.zeros(shape, dtype=np.float64)
    counts = np.zeros(shape, dtype=np.int32)
    cuda = device.type == "cuda"
    forward_seconds = 0.0
    model.eval()

    for start in range(0, len(windows), batch_size):
        batch = windows[start : start + batch_size]
        slices = [(slice(w.row, w.row + w.height), slice(w.col, w.col + w.width)) for w in batch]
        earlier = torch.from_numpy(np.stack([scene.earlier[:, r, c] for r, c in slices]))
        later = torch.from_numpy(np.stack([scene.later[:, r, c] for r, c in slices]))
        earlier, later = earlier.to(device), later.to(device)

        if start == 0:
            # Warm up each scene's normal batch shape before measuring forward passes.
            with torch.autocast(device.type, enabled=cuda and mixed_precision):
                model(earlier, later)
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
        if cuda:
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.autocast(device.type, enabled=cuda and mixed_precision):
            logits = model(earlier, later)
        if cuda:
            torch.cuda.synchronize(device)
        forward_seconds += time.perf_counter() - started

        if logits.shape != (len(batch), 1, patch_size, patch_size):
            raise ValueError(f"unexpected model output shape: {tuple(logits.shape)}")
        probabilities = logits[:, 0].float().sigmoid().cpu().numpy()
        if not np.isfinite(probabilities).all():
            raise ValueError("model returned nonfinite probabilities")
        for (row, col), probability in zip(slices, probabilities, strict=True):
            totals[row, col] += probability
            counts[row, col] += 1
        del earlier, later, logits

    if not (counts > 0).all():
        raise ValueError("dense windows do not cover the scene")
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    return DensePrediction(totals / counts, forward_seconds, len(windows), peak)
