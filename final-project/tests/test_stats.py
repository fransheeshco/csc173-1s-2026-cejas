import numpy as np

from eurominenet_pilot.stats import RunningBandStats


def test_streaming_stats_match_numpy() -> None:
    first = np.array([[[1, 2], [3, 4]], [[10, 20], [30, 40]]], dtype=np.float32)
    second = np.array([[[5, 6]], [[50, 60]]], dtype=np.float32)
    stats = RunningBandStats.empty(2)
    stats.update(first)
    stats.update(second)
    combined = np.concatenate([first.reshape(2, -1), second.reshape(2, -1)], axis=1)
    np.testing.assert_allclose(stats.mean, combined.mean(axis=1))
    np.testing.assert_allclose(stats.std, combined.std(axis=1))


def test_invalid_pixels_are_ignored() -> None:
    image = np.array([[[1, 999]], [[2, 999]]], dtype=np.float32)
    stats = RunningBandStats.empty(2)
    stats.update(image, np.array([[True, False]]))
    assert stats.count == 1
    np.testing.assert_array_equal(stats.mean, [1, 2])
