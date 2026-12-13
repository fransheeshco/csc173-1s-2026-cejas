import pytest

torch = pytest.importorskip("torch")

from eurominenet_pilot.losses import BCEDiceLoss


def test_bce_dice_loss_ignores_invalid_pixels() -> None:
    loss = BCEDiceLoss(pos_weight=2.0)
    target = torch.tensor([[[[1.0, 0.0]]]])
    valid = torch.tensor([[[[True, False]]]])
    logits_a = torch.tensor([[[[0.3, -100.0]]]])
    logits_b = torch.tensor([[[[0.3, 100.0]]]])

    assert torch.allclose(
        loss(logits_a, target, valid), loss(logits_b, target, valid), atol=1e-6
    )
