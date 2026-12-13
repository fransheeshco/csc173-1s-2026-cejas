import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")

from eurominenet_pilot import evaluation, reconstruction
from eurominenet_pilot.cache import sha256_file
from eurominenet_pilot.cli import main
from eurominenet_pilot.io import RasterSpec
from eurominenet_pilot.splits import YearPair


class PixelModel(torch.nn.Module):
    def forward(self, earlier, later):
        return later[:, :1]


class PatchCornerModel(torch.nn.Module):
    def forward(self, earlier, later):
        return later[:, :1, :1, :1].expand_as(later[:, :1])


def test_dense_overlap_uses_probability_mean_and_all_edges():
    height, width = 5, 7
    expected = [0.2, 0.2, 0.3, (0.2 + 0.4 + 0.8) / 3, 0.6, 0.6, 0.8]
    probabilities = np.array([0.2, 0.1, 0.4, 0.8, 0.1, 0.1, 0.1])
    logits = np.log(probabilities / (1 - probabilities)).astype(np.float32)
    image = np.broadcast_to(logits, (1, height, width))
    scene = reconstruction.Scene(
        image,
        image,
        np.zeros((height, width), dtype=np.uint8),
        np.ones((height, width), dtype=bool),
        RasterSpec(width, height, 1, None, ()),
    )
    result = reconstruction.predict_scene(
        PatchCornerModel(),
        scene,
        patch_size=4,
        stride=2,
        batch_size=4,
        device=torch.device("cpu"),
        mixed_precision=False,
    )
    assert result.windows == 6
    assert result.peak_gpu_memory_bytes is None
    np.testing.assert_allclose(result.probability, np.tile(expected, (height, 1)), atol=1e-7)


def test_zero_reference_area_and_invalid_pixel_metrics():
    scene = reconstruction.Scene(
        np.empty((1, 2, 2)),
        np.empty((1, 2, 2)),
        np.zeros((2, 2), dtype=np.uint8),
        np.array([[True, False], [True, True]]),
        RasterSpec(2, 2, 1, None, ()),
    )
    prediction = reconstruction.DensePrediction(np.array([[0.9, 1], [0.3, 0.1]]), 0.01, 1, None)
    scores, errors = evaluation._scene_scores(scene, prediction, threshold=0.5, pixel_area=100)
    assert scores["average_precision"] is None
    assert scores["absolute_percentage_area_error"] is None
    assert scores["absolute_area_error_m2"] == 100
    assert scores["valid_pixels"] == 3
    np.testing.assert_array_equal(errors, [[2, 255], [0, 0]])


def _write_site(site_root: Path) -> None:
    for kind in ("image", "label"):
        (site_root / kind).mkdir(parents=True)
    height, width = 9, 13
    for year in range(2015, 2023):
        image = np.full((10, height, width), -4, dtype=np.float32)
        label = np.zeros((height, width), dtype=np.uint8)
        if year == 2022:
            label[0, [0, 2, 3]] = 255
            label[-1, -1] = 255
            image[0, 0, [0, 2, 3, 4]] = [3, 1, -999, 2]
        else:
            label[0, 1] = 255
        profile = {
            "driver": "GTiff",
            "height": height,
            "width": width,
            "crs": "EPSG:32634",
            "transform": from_origin(500000, 7200000, 10, 10),
        }
        with rasterio.open(
            site_root / "image" / f"Year{year}.tif",
            "w",
            **profile,
            count=10,
            dtype="float32",
            nodata=-999,
        ) as raster:
            raster.write(image)
        with rasterio.open(
            site_root / "label" / f"Year{year}.tif",
            "w",
            **profile,
            count=1,
            dtype="uint8",
        ) as raster:
            raster.write(label, 1)


@pytest.fixture
def frozen_fixture(tmp_path):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    normalization = prepared / "normalization.json"
    normalization.write_text(
        json.dumps(
            {
                "source_years": list(range(2015, 2022)),
                "mean": [0] * 10,
                "std": [1] * 10,
            }
        )
    )
    training_config = {
        "models": list(evaluation.MODELS),
        "seeds": [173, 317, 911],
        "optimization": {"batch_size": 4, "mixed_precision": False},
    }
    site_config = {
        "imagery": {"bands": [f"band-{i}" for i in range(10)], "pixel_size_metres": 10},
        "patches": {"size": 8, "stride": 4},
    }
    run_dirs = []
    for model, threshold in zip(evaluation.MODELS, (0.5, 0.8), strict=True):
        run_dir = tmp_path / "runs" / f"{model}-seed-173"
        run_dir.mkdir(parents=True)
        checkpoint = run_dir / "best-validation-loss.pt"
        torch.save(
            {
                "model_name": model,
                "seed": 173,
                "epoch": 0,
                "validation_loss": 0.2,
                "smoke_run": False,
                "model_state_dict": PixelModel().state_dict(),
            },
            checkpoint,
        )
        (run_dir / "run.json").write_text(
            json.dumps(
                {
                    "model": model,
                    "seed": 173,
                    "best_epoch": 0,
                    "best_validation_loss": 0.2,
                    "completed_epochs": 1,
                    "smoke_run": False,
                    "test_split_accessed": False,
                    "checkpoint_sha256": sha256_file(checkpoint),
                    "normalization_sha256": sha256_file(normalization),
                    "training_config": training_config,
                    "selected_validation_threshold": {"threshold": threshold},
                }
            )
        )
        run_dirs.append(run_dir)

    manifest = tmp_path / "frozen.json"
    training_path, site_path = tmp_path / "training.json", tmp_path / "site.json"
    training_path.write_text(json.dumps(training_config))
    site_path.write_text(json.dumps(site_config))
    assert (
        main(
            [
                "freeze-evaluation",
                str(prepared),
                str(manifest),
                "--training-config",
                str(training_path),
                "--site-config",
                str(site_path),
                "--runs",
                *map(str, run_dirs),
            ]
        )
        == 0
    )
    return prepared, manifest, run_dirs


def test_shared_evaluator_matches_both_models_on_development_rasters(
    tmp_path, frozen_fixture, monkeypatch
):
    prepared, manifest, _ = frozen_fixture
    site_root = tmp_path / "site"
    output = tmp_path / "evaluation"
    _write_site(site_root)
    built_models = []

    def fixture_model(name, *, pretrained):
        assert pretrained is False
        built_models.append(name)
        return PixelModel()

    monkeypatch.setattr(evaluation, "build_model", fixture_model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert main(["evaluate", str(site_root), str(prepared), str(manifest), str(output)]) == 0
    report = json.loads((output / "evaluation.json").read_text())
    assert built_models == list(evaluation.MODELS)
    assert report["test_split_accessed"] is False
    assert report["supports_siamese"] is None
    assert report["matched_seeds"] == [173]
    assert report["siamese_minus_early_fusion_macro_f1"] == pytest.approx(0.4 - 2 / 3)
    early, siamese = report["runs"]
    for run in (early, siamese):
        assert [(r["year_a"], r["year_b"]) for r in run["pairs"]] == [
            (year, 2022) for year in range(2015, 2022)
        ]
        assert all(row["valid_pixels"] == 116 for row in run["pairs"])
        assert len(report["models"][run["model"]]["pairs"]) == 7
    row = early["pairs"][0]
    assert row["true_positive"] == 2
    assert row["false_positive"] == row["false_negative"] == 1
    assert row["average_precision"] == pytest.approx((1 + 2 / 3 + 3 / 116) / 3)
    assert row["absolute_area_error_m2"] == 0
    assert siamese["pairs"][0]["absolute_percentage_area_error"] == pytest.approx(100 / 3)
    with rasterio.open(output / row["error_map"]) as raster:
        assert raster.crs.to_epsg() == 32634
        assert raster.transform == from_origin(500000, 7200000, 10, 10)
        assert "10.14278/rodare.4656" in raster.tags()["attribution"]
        assert raster.nodata == 255
        assert raster.colormap(1)[1] == evaluation.ERROR_CLASSES[1][1]
        errors = raster.read(1)
        np.testing.assert_array_equal(errors[0, :5], [1, 0, 1, 255, 2])
        assert errors[-1, -1] == 3


def test_held_out_access_requires_opt_in_before_files_are_read(tmp_path):
    absent = tmp_path / "absent"
    with pytest.raises(PermissionError, match="explicit final evaluation"):
        reconstruction.load_scene(absent, YearPair(2015, 2023, "test"), None, None)
    with pytest.raises(PermissionError, match="--allow-test"):
        evaluation.evaluate(absent, absent, absent, absent, split="test")


@pytest.mark.parametrize("tamper_with", ["checkpoint", "threshold", "normalization"])
def test_frozen_inputs_are_verified_before_scene_reads(tmp_path, frozen_fixture, tamper_with):
    prepared, manifest, run_dirs = frozen_fixture
    run_dir = run_dirs[0]
    if tamper_with == "checkpoint":
        with (run_dir / "best-validation-loss.pt").open("ab") as stream:
            stream.write(b"changed")
    elif tamper_with == "threshold":
        run_json = run_dir / "run.json"
        payload = json.loads(run_json.read_text())
        payload["selected_validation_threshold"]["threshold"] = 0.1
        run_json.write_text(json.dumps(payload))
    else:
        with (prepared / "normalization.json").open("a") as stream:
            stream.write("\n")
    with pytest.raises(ValueError, match="checksum differs|differs from the frozen manifest"):
        evaluation.evaluate(
            tmp_path / "absent",
            prepared,
            manifest,
            tmp_path / "output",
        )
    assert not (tmp_path / "output").exists()


def test_freeze_rejects_incomplete_seed_cohort(tmp_path, frozen_fixture):
    prepared, manifest, run_dirs = frozen_fixture
    frozen = json.loads(manifest.read_text())
    with pytest.raises(ValueError, match="matched, predeclared seed"):
        evaluation.freeze_evaluation(
            prepared,
            run_dirs[:1],
            tmp_path / "unmatched.json",
            frozen["training_config"],
            frozen["site_config"],
        )
    assert not (tmp_path / "unmatched.json").exists()


def test_matched_seed_and_pair_macros_use_equal_weights():
    results = []
    cohort = {"early_fusion": [(0.1, 0.5), (0.3, 0.7)], "siamese": [(0.2, 0.5), (0.1, 0.92)]}
    for model, per_seed in cohort.items():
        for seed, pair_scores in zip((173, 317), per_seed, strict=True):
            pairs = [
                {
                    **dict.fromkeys(evaluation.SUMMARY_METRICS),
                    "year_a": 2015,
                    "year_b": year,
                    "f1": f1,
                    "valid_pixels": pixels,
                }
                for year, f1, pixels in zip((2023, 2024), pair_scores, (100, 10000), strict=True)
            ]
            results.append(
                {
                    "model": model,
                    "seed": seed,
                    "pairs": pairs,
                    "macro": evaluation._average(pairs),
                    "peak_gpu_memory_bytes": None,
                }
            )
    summary = evaluation._summarize(results, [173, 317], "test")
    assert summary["models"]["early_fusion"]["macro"]["f1"] == pytest.approx(0.4)
    assert summary["models"]["siamese"]["macro"]["f1"] == pytest.approx(0.43)
    assert summary["models"]["siamese"]["pairs"][0]["f1"] == pytest.approx(0.15)
    assert summary["models"]["siamese"]["pairs"][1]["f1"] == pytest.approx(0.71)
    assert summary["supports_siamese"] is True


def test_freeze_rejects_smoke_run(tmp_path, frozen_fixture):
    prepared, manifest, run_dirs = frozen_fixture
    run_path = run_dirs[0] / "run.json"
    run = json.loads(run_path.read_text())
    run["smoke_run"] = True
    run_path.write_text(json.dumps(run))
    frozen = json.loads(manifest.read_text())
    with pytest.raises(ValueError, match="completed, non-smoke development run"):
        evaluation.freeze_evaluation(
            prepared,
            run_dirs,
            tmp_path / "smoke.json",
            frozen["training_config"],
            frozen["site_config"],
        )
