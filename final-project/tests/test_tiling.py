import pytest

from eurominenet_pilot.tiling import axis_starts, generate_windows


def test_axis_starts_cover_trailing_edge_once() -> None:
    assert axis_starts(300, 128, 64) == [0, 64, 128, 172]


def test_windows_are_deterministic() -> None:
    windows = generate_windows(256, 300, 128, 64)
    assert len(windows) == 12
    assert windows[0].row == 0 and windows[0].col == 0
    assert windows[-1].row == 128 and windows[-1].col == 172


def test_small_raster_needs_explicit_policy() -> None:
    with pytest.raises(ValueError):
        axis_starts(64, 128, 64)
