import pytest

torch = pytest.importorskip("torch")

from eurominenet_pilot.metrics import binary_metrics, select_validation_threshold


def test_binary_metrics_respect_valid_mask() -> None:
    probability = torch.tensor([0.9, 0.8, 0.4, 0.1])
    target = torch.tensor([1, 0, 1, 0])
    valid = torch.tensor([True, False, True, True])

    result = binary_metrics(probability, target, valid, threshold=0.5)

    assert result.true_positive == 1
    assert result.false_positive == 0
    assert result.false_negative == 1
    assert result.true_negative == 1
    assert result.f1 == pytest.approx(2 / 3)


def test_threshold_is_selected_on_highest_f1() -> None:
    probability = torch.tensor([0.9, 0.6, 0.4, 0.1])
    target = torch.tensor([1, 1, 0, 0])
    valid = torch.ones(4, dtype=torch.bool)

    best, sweep = select_validation_threshold(
        probability, target, valid, thresholds=[0.3, 0.5, 0.7]
    )

    assert len(sweep) == 3
    assert best.threshold == 0.5
    assert best.f1 == 1.0
