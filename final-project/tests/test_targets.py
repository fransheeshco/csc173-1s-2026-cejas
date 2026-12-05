import numpy as np
import pytest

from eurominenet_pilot.targets import expansion_mask


def test_expansion_excludes_contraction() -> None:
    earlier = np.array([[0, 255], [255, 0]], dtype=np.uint8)
    later = np.array([[255, 0], [255, 0]], dtype=np.uint8)
    expected = np.array([[1, 0], [0, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(expansion_mask(earlier, later), expected)


def test_expansion_requires_aligned_shapes() -> None:
    with pytest.raises(ValueError):
        expansion_mask(np.zeros((2, 2)), np.zeros((3, 2)))
