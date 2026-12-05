"""Streaming, training-years-only per-band statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class RunningBandStats:
    count: int
    mean: NDArray[np.float64]
    m2: NDArray[np.float64]

    @classmethod
    def empty(cls, bands: int) -> "RunningBandStats":
        if bands <= 0:
            raise ValueError("bands must be positive")
        return cls(0, np.zeros(bands, dtype=np.float64), np.zeros(bands, dtype=np.float64))

    def update(self, image: NDArray[np.generic], valid: NDArray[np.bool_] | None = None) -> None:
        if image.ndim != 3:
            raise ValueError(f"expected band-first image, got shape {image.shape}")
        if image.shape[0] != self.mean.size:
            raise ValueError(f"expected {self.mean.size} bands, got {image.shape[0]}")
        pixels = np.asarray(image, dtype=np.float64).reshape(image.shape[0], -1)
        finite = np.all(np.isfinite(pixels), axis=0)
        if valid is not None:
            if valid.shape != image.shape[1:]:
                raise ValueError("valid mask must match image height and width")
            finite &= valid.reshape(-1)
        pixels = pixels[:, finite]
        batch_count = pixels.shape[1]
        if batch_count == 0:
            return
        batch_mean = pixels.mean(axis=1)
        batch_m2 = np.square(pixels - batch_mean[:, None]).sum(axis=1)
        if self.count == 0:
            self.count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2
            return
        total = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean += delta * (batch_count / total)
        self.m2 += batch_m2 + np.square(delta) * self.count * batch_count / total
        self.count = total

    @property
    def std(self) -> NDArray[np.float64]:
        if self.count < 2:
            raise ValueError("at least two valid pixels are required")
        return np.sqrt(self.m2 / self.count)
