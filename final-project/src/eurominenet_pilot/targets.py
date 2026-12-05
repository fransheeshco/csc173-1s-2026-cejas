"""Binary label conversion and visible-expansion target construction."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def binary_mask(mask: NDArray[np.generic]) -> NDArray[np.bool_]:
    if mask.ndim != 2:
        raise ValueError(f"expected a 2-D label mask, got shape {mask.shape}")
    return np.asarray(mask != 0, dtype=np.bool_)


def expansion_mask(
    earlier: NDArray[np.generic], later: NDArray[np.generic]
) -> NDArray[np.uint8]:
    """Compute E(a,b) = M_b AND NOT M_a without counting contraction."""
    if earlier.shape != later.shape:
        raise ValueError(f"label shapes do not match: {earlier.shape} vs {later.shape}")
    result = binary_mask(later) & ~binary_mask(earlier)
    return result.astype(np.uint8, copy=False)
