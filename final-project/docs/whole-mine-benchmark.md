# EuroMineNet whole-mine benchmark

Compare the early-fusion and Siamese U-Nets with optical, optical plus texture, optical plus radar, and all three inputs. Each configuration uses seeds 173, 317, and 911. The split groups all years and patches from a mine together.

The first cohort targets 21 training, four validation, and five test mines. Eligibility requires all seven consecutive pairs between 2017 and 2024. The audit checks that optical, radar, and labels align to the same grids, verifies label encoding, and requires at least one 128 × 128 window with 80% common valid pixels per pair. A mine gets one Sentinel-1 orbit track across the entire series. June–September VH composites use the median of up to six evenly spaced overpasses annually and require at least three valid overpasses per pixel. The catalog screen records potential coverage. The pixel audit records measured coverage and the exact common mask hash per pair.

Mine selection interleaves countries in a reproducible order and skips overlapping study extents. The prior 32 EuroMineNet mines and their overlapping extents are excluded from the new test group because they already informed the project. Björkdal is excluded from the entire cohort. The audit does not use the extent of reference expansion or model scores to choose mines.

The frozen split binds the run configurations, and one prepared patch manifest supplies all eight combinations. Training mines supply the texture quantization and normalization statistics. Validation mines select checkpoints and thresholds. Dense test scoring checks the frozen masks before using each pair.

## Reproduce

Run from the repository root with the project installed and the training dependencies available.

```bash
benchmark=final-project/artifacts/whole-mine-benchmark-v1

.venv/bin/python final-project/tools/audit_eurominenet.py "$benchmark/catalog"
.venv/bin/python final-project/tools/verify_eurominenet_inputs.py \
  "$benchmark/catalog" "$benchmark" --previous-split "$benchmark/previous-optical-split.json"

.venv/bin/python -m eurominenet_pilot.whole_mine_benchmark "$benchmark" prepare
.venv/bin/python -m eurominenet_pilot.whole_mine_benchmark "$benchmark" fit --seed 173
.venv/bin/python -m eurominenet_pilot.whole_mine_benchmark "$benchmark" fit --seed 317
.venv/bin/python -m eurominenet_pilot.whole_mine_benchmark "$benchmark" fit --seed 911
.venv/bin/python -m eurominenet_pilot.whole_mine_benchmark "$benchmark" score
```

A resumed fit uses the existing checkpoint for the same input, architecture, and seed. The score command checks all 24 completed runs before opening the test scenes, and records the checkpoint cohort in `frozen-evaluation.json`. The final `comparison.json` reports both architectures' mean expansion F1 and stable-ground false-alarm rates and includes scores for each mine and seed.

Sources: [EuroMineNet dataset](https://doi.org/10.14278/rodare.4656) and [Planetary Computer Sentinel-1 RTC collection](https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc).
