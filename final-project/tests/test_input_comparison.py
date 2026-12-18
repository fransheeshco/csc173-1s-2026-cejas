import numpy as np
import pytest
from eurominenet_pilot.input_comparison import glcm_contrast
from eurominenet_pilot.radar import _composite, _report_pairs


def test_glcm_contrast_counts_only_pairs_inside_window():
    swir = np.tile(np.arange(5, dtype=np.float32), (5, 1))
    valid = np.ones_like(swir, dtype=bool)
    texture = glcm_contrast(swir, valid, 0, 5, levels=5)

    # At the center, horizontal and diagonal pairs differ by one and vertical pairs are equal.
    assert texture[2, 2] == pytest.approx((20 + 16 + 16) / (20 + 20 + 16 + 16))
    # At the corner, only the 3×3 intersection with the raster contributes.
    assert texture[0, 0] == pytest.approx((6 + 4 + 4) / (6 + 6 + 4 + 4))
    valid[:, 1:] = False
    texture = glcm_contrast(swir, valid, 0, 5, levels=5)
    assert np.all(texture[:, 0] == 0)
    assert np.isnan(texture[:, 1:]).all()


def test_composite_uses_linear_power_and_masks_insufficient_observations():
    observations = [
        np.array([[value, other]], dtype=np.float32)
        for value, other in ((1, 3), (4, 14), (16, np.nan), (64, np.nan))
    ]
    db, count = _composite(observations)
    np.testing.assert_array_equal(count, [[4, 2]])
    assert db[0, 0] == pytest.approx(10 * np.log10(10))
    assert np.isnan(db[0, 1])


def test_radar_pair_coverage_reports_all_endpoint_splits():
    optical = {year: np.ones((4, 4), dtype=bool) for year in range(2015, 2025)}
    radar = {year: mask.copy() for year, mask in optical.items()}
    radar[2024][:] = False
    pairs = _report_pairs(optical, radar, {"size": 4, "stride": 4, "max_invalid_fraction": 0.2})

    assert len(pairs) == 45
    assert sum(row["usable_windows"] for row in pairs) == 36
    assert all(row["split"] == "test" for row in pairs if row["later"] == 2024)
