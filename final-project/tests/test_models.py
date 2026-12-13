import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from eurominenet_pilot.models import (
    EarlyFusionUNet,
    SiameseUNet,
    early_fusion_input_weight,
    sentinel2_input_weight,
)


def test_pretrained_band_mapping_and_symmetric_early_fusion() -> None:
    rgb = torch.zeros((2, 3, 1, 1))
    rgb[:, 0] = 1.0
    rgb[:, 1] = 2.0
    rgb[:, 2] = 3.0

    sentinel = sentinel2_input_weight(rgb)
    early = early_fusion_input_weight(rgb)

    assert sentinel.shape == (2, 10, 1, 1)
    assert torch.equal(sentinel[:, 0], rgb[:, 2])
    assert torch.equal(sentinel[:, 1], rgb[:, 1])
    assert torch.equal(sentinel[:, 2], rgb[:, 0])
    assert torch.all(sentinel[:, 3:] == 2.0)
    assert torch.equal(early[:, :10], early[:, 10:])
    assert torch.allclose(early[:, :10] + early[:, 10:], sentinel)


@pytest.mark.parametrize("model_type", [SiameseUNet, EarlyFusionUNet])
def test_models_return_full_resolution_logits(model_type: type[torch.nn.Module]) -> None:
    model = model_type(pretrained=False).eval()
    earlier = torch.randn(1, 10, 128, 128)
    later = torch.randn(1, 10, 128, 128)

    with torch.no_grad():
        logits = model(earlier, later)

    assert logits.shape == (1, 1, 128, 128)


def test_siamese_uses_one_shared_encoder_instance() -> None:
    model = SiameseUNet(pretrained=False)
    encoder_modules = [module for name, module in model.named_children() if name == "encoder"]
    assert len(encoder_modules) == 1
