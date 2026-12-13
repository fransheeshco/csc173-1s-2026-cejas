import csv
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eurominenet_pilot import training
from eurominenet_pilot.cache import sha256_file


class TinyChangeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classifier = torch.nn.Conv2d(20, 1, kernel_size=1)

    def forward(self, earlier: torch.Tensor, later: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.cat((earlier, later), dim=1))


def _prepared_fixture(root: Path) -> None:
    (root / "normalization.json").write_text(
        json.dumps(
            {
                "source_years": list(range(2015, 2022)),
                "mean": [0] * 10,
                "std": [1] * 10,
            }
        )
    )
    rows = []
    for split, count in (("train", 2), ("validation", 1)):
        patch_dir = root / "patches" / split / "2015_2016"
        patch_dir.mkdir(parents=True)
        for index in range(count):
            patch_path = patch_dir / f"{split}-{index}.npz"
            rng = np.random.default_rng(index)
            target = np.zeros((16, 16), dtype=np.uint8)
            target[2:6, 3:8] = 1
            np.savez_compressed(
                patch_path,
                image_a=rng.normal(size=(10, 16, 16)).astype(np.float32),
                image_b=rng.normal(size=(10, 16, 16)).astype(np.float32),
                target=target,
                valid=np.ones((16, 16), dtype=np.uint8),
            )
            rows.append(
                {
                    "patch_id": f"{split}-{index}",
                    "split": split,
                    "year_a": 2015,
                    "year_b": 2016,
                    "path": str(patch_path.relative_to(root)),
                }
            )
    with (root / "patch_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _config() -> dict[str, object]:
    return {
        "models": ["early_fusion"],
        "pretrained_encoder": False,
        "seeds": [173],
        "optimization": {
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "batch_size": 1,
            "gradient_accumulation_steps": 1,
            "maximum_epochs": 3,
            "early_stopping_patience": 10,
            "mixed_precision": True,
        },
        "loss": {"bce_weight": 0.5, "dice_weight": 0.5},
        "threshold_selection": {"minimum": 0.4, "maximum": 0.6, "step": 0.1},
    }


def test_interrupted_training_resumes_from_latest_completed_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared_root = tmp_path / "prepared"
    output_root = tmp_path / "run"
    prepared_root.mkdir()
    _prepared_fixture(prepared_root)
    monkeypatch.setattr(training, "build_model", lambda *args, **kwargs: TinyChangeModel())
    original_train_epoch = training._train_epoch
    calls = 0

    def interrupt_second_epoch(*args: object, **kwargs: object) -> float:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        return original_train_epoch(*args, **kwargs)

    monkeypatch.setattr(training, "_train_epoch", interrupt_second_epoch)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        training.run_training(prepared_root, output_root, "early_fusion", 173, _config())

    latest = torch.load(
        output_root / "latest-training-state.pt", map_location="cpu", weights_only=False
    )
    assert latest["next_epoch"] == 1
    assert latest["rng_state"]["torch"].device.type == "cpu"
    if torch.cuda.is_available():
        assert latest["rng_state"]["cuda"]
        assert latest["scaler_state_dict"]
    assert not (output_root / "run.json").exists()

    monkeypatch.setattr(training, "_train_epoch", original_train_epoch)
    result = training.run_training(
        prepared_root, output_root, "early_fusion", 173, _config(), resume=True
    )

    assert result["resumed_from_epoch"] == 1
    assert result["completed_epochs"] == 3
    assert [row["epoch"] for row in result["history"]] == [0, 1, 2]
    assert result["test_split_accessed"] is False
    assert result["normalization_sha256"] == sha256_file(prepared_root / "normalization.json")
    assert result["checkpoint_sha256"] == sha256_file(output_root / "best-validation-loss.pt")

    completed = training.run_training(
        prepared_root, output_root, "early_fusion", 173, _config(), resume=True
    )
    assert completed["already_complete"] is True


def test_resume_promotes_pending_best_and_matches_uninterrupted_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared_root = tmp_path / "prepared"
    prepared_root.mkdir()
    _prepared_fixture(prepared_root)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(training, "build_model", lambda *args, **kwargs: TinyChangeModel())
    original_loader = training.DataLoader

    def local_loader(*args, **kwargs):
        return original_loader(*args, **{**kwargs, "num_workers": 0})

    monkeypatch.setattr(training, "DataLoader", local_loader)
    uninterrupted_root = tmp_path / "uninterrupted"
    interrupted_root = tmp_path / "interrupted"
    config = _config()
    reference = training.run_training(
        prepared_root, uninterrupted_root, "early_fusion", 173, config
    )
    original_replace = Path.replace

    def interrupt_promotion(path: Path, destination: Path) -> Path:
        if path.name == ".pending-best.pt":
            raise RuntimeError("simulated interruption before best checkpoint promotion")
        return original_replace(path, destination)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "replace", interrupt_promotion)
        with pytest.raises(RuntimeError, match="before best checkpoint promotion"):
            training.run_training(prepared_root, interrupted_root, "early_fusion", 173, config)

    assert (interrupted_root / "latest-training-state.pt").is_file()
    assert (interrupted_root / ".pending-best.pt").is_file()
    assert not (interrupted_root / "best-validation-loss.pt").exists()
    resumed = training.run_training(
        prepared_root, interrupted_root, "early_fusion", 173, config, resume=True
    )
    assert resumed["resumed_from_epoch"] == 1
    assert resumed["history"] == reference["history"]
    assert resumed["best_epoch"] == reference["best_epoch"]
    assert resumed["selected_validation_threshold"] == reference["selected_validation_threshold"]
    assert not (interrupted_root / ".pending-best.pt").exists()
    resumed_state = torch.load(resumed["checkpoint"], weights_only=True)["model_state_dict"]
    reference_state = torch.load(reference["checkpoint"], weights_only=True)["model_state_dict"]
    for name in reference_state:
        torch.testing.assert_close(resumed_state[name], reference_state[name], rtol=0, atol=0)
