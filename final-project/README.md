# EuroMineNet Björkdal Pilot

**CSC173 Intelligent Systems Final Project**\
*Mindanao State University - Iligan Institute of Technology*\
**Student:** Francis Nelson Cejas, 2023-1209\
**Semester:** AY 2025-2026 Sem 1

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch 2.2–2.x](https://img.shields.io/badge/PyTorch-2.2%2B%2C%20%3C3-orange)](https://pytorch.org/)

## Abstract

Annual satellite images can reveal new surface-mining activity, but seasonal changes and other
disturbances can resemble expansion. This project uses aligned images and annual footprint labels
from EuroMineNet to segment newly visible mining areas. It compares two ResNet-18 U-Nets. The
early-fusion baseline stacks the earlier and later inputs before encoding, while the Siamese model
encodes each date with shared weights and combines features at each resolution. On 17 held-out
year pairs at Sweden’s Björkdal Gold Mine, the Siamese model achieved 0.6493 macro F1 across three
matched seeds, compared with 0.6135 for early fusion. The 0.0358 gain exceeded the prespecified
0.03 target. A second experiment held out five entire mines and compared Sentinel-2 optical inputs
with combinations of optical imagery, optical texture, and Sentinel-1 VH radar. Siamese with
optical and radar achieved the highest mean expansion F1 at 17.72%, with a 0.21% false-alarm rate
on stable ground. Performance on the held-out mines leaves substantial room for improvement. The
project contributes reproducible temporal and mine-level splits, matched architecture and input
comparisons, and a browser demo for inspecting both models’ predictions on the same image pair.

## Table of Contents

- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)
- [GitHub Pages](#github-pages)

## Introduction

### Problem Statement

Monitoring surface-mine expansion requires distinguishing newly visible mining footprint from
other changes in the landscape. Manual comparison of annual imagery is time-consuming. This
project studies the problem at an annotated Swedish mine as a first step toward evaluating the
method on annotated Philippine mining sites.

### Objectives

- Derive pixel-level expansion targets from earlier and later annual footprint labels.
- Compare early fusion and Siamese feature fusion under matched training conditions and test whether
  Siamese improves future-year macro F1 at Björkdal by at least 0.03.
- Evaluate both architectures on unseen mines and measure how optical texture and radar affect
  expansion detection and false alarms.

[Project proposal](proposal.md) · [Progress report](progress.md) · [Presentation](presentation-link.md)

| Björkdal Gold Mine, 2022 | Björkdal Gold Mine, 2024 |
| --- | --- |
| ![Sentinel-2 view of the Björkdal Gold Mine in 2022](site-assets/bjorkdal-2022.webp) | ![Sentinel-2 view of the Björkdal Gold Mine in 2024](site-assets/bjorkdal-2024.webp) |

Imagery from [EuroMineNet, Yu et al. (2026)](https://doi.org/10.14278/rodare.4656), CC BY 4.0.

## Related Work

EuroMineNet supplies annual Sentinel-2 imagery and mining-footprint labels for European mines [1].
U-Net uses skip connections to combine spatial detail and contextual features for dense segmentation
[2]. Daudt et al. compare early fusion and Siamese encoders on co-registered satellite image pairs
[3]. This project applies a matched comparison to mining-footprint additions and evaluates how
texture and radar affect performance on unseen mines.

## Methodology

### Dataset

| Protocol | Training | Validation | Test |
| --- | --- | --- | --- |
| Björkdal future-year pilot | 21 pairs ending in 2016–2021 | 7 pairs ending in 2022 | 17 pairs ending in 2023–2024 |
| Whole-mine benchmark | 21 mines | 4 mines | 5 mines |

The pilot uses ten Sentinel-2 bands at 10 m resolution and all 45 chronologically ordered pairs
from 2015–2024. The whole-mine benchmark uses seven consecutive pairs per mine from 2017–2024.
It tests optical, optical plus B11 texture, optical plus annual Sentinel-1 VH radar, and all
three inputs. The target marks pixels inside the later footprint and outside the earlier
footprint.

The pipeline aligns imagery and labels, calculates normalization from training data, and uses
128 × 128 patches at stride 64 with explicit edge coverage. It retains eligible positive training
patches and samples eligible negatives with a fixed seed. Training applies synchronized flips and
quarter-turn rotations to both images, the target, and the validity mask. Invalid pixels are
excluded from loss and scoring.

The [acquisition report](docs/acquisition-readiness.md) documents the archive checks and
identification of Björkdal as `Sweden_7`. The [preprocessing report](docs/preprocessing-checkpoint.md)
records the verified 495.9 MB cache of 2,060 selected patches. See the
[input comparison](docs/input-comparison.md) and [whole-mine benchmark](docs/whole-mine-benchmark.md)
for radar processing and mine eligibility.

<details>
<summary>Dataset layout and input assumptions</summary>

The official EuroMineNet utilities expect this layout for each site:

```text
<site-directory>/
├── image/Year2015.tif ... image/Year2024.tif
└── label/Year2015.tif ... label/Year2024.tif
```

The public code identifies Swedish sites only as `Sweden_1`, `Sweden_2`, and so on. Spatial ranking
against the cited mine coordinate found `Sweden_7` as the unique containing raster, with its raster
centroid approximately 0.57 km from the reference point. An RGB/mask quicklook then confirmed the
open-pit footprint. The evidence filenames and method are recorded in
[`configs/bjorkdal.json`](configs/bjorkdal.json).

Other recorded assumptions:

- band order is the conventional 10-band Sentinel-2 order
  `B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12`; verify this against archive metadata before model training;
- labels may contain `0/255` (official preprocessing convention) or `0/1`;
- the Björkdal label GeoTIFFs have no CRS or geotransform. They are accepted only because their
  pixel dimensions match their paired images; any label carrying explicit spatial metadata must
  still match the image exactly. This publisher limitation is recorded in the run report;
- Rasterio validity masks and non-finite values define invalid/no-data pixels;
- the current benchmark utilities do not expose a cloud-quality layer, so
  `max_invalid_fraction` is **not** a cloud detector. A documented cloud rule must be added if the
  archive contains a suitable quality mask; otherwise cloud filtering must remain a study limitation;
- rasters smaller than one 128-pixel patch fail explicitly rather than introducing an undocumented
  padding rule.

</details>

### Architecture

```mermaid
flowchart LR
    A["Earlier image"] --> C["Stack input bands"]
    B["Later image"] --> C
    C --> D["ResNet-18 encoder"]
    D --> E["U-Net decoder"]
    E --> F["Early-fusion expansion logits"]
    A --> G["Encode earlier image"]
    B --> H["Encode later image"]
    G ~~~ H
    G --> I["Concatenate features at all five scales"]
    H --> I
    I --> J["U-Net decoder"]
    J --> K["Siamese expansion logits"]
    W["Shared ResNet-18 weights"] -.-> G
    W -.-> H
```

Both encoders start from ImageNet-pretrained weights. Early fusion initializes both temporal
halves of its first convolution symmetrically. See the [modeling notes](docs/modeling-and-training.md)
and [model definitions](src/eurominenet_pilot/models.py).

| Pilot hyperparameter | Value |
| --- | --- |
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Weight decay | 0.0001 |
| Batch size | 8 patches with 2 gradient accumulation steps |
| Maximum epochs | 40 |
| Early stopping | 7 epochs without validation loss improvement |
| Loss | Equal-weight masked BCE and soft Dice |
| Seeds | 173, 317, 911 |

The loss derives the positive class weight from training data. Each run selects the checkpoint by
validation loss and the expansion threshold by validation F1. Both are frozen before test scoring.
See the [training configuration](configs/training.json).

### Training Code Snippet

Run the project’s [training entry point](src/eurominenet_pilot/training.py) from the repository
root after preparing the Björkdal cache.

```bash
.venv/bin/eurominenet-pilot train /path/to/prepared /path/to/runs \
  --model siamese --seed 173
```

Use `--model early_fusion` for the matched baseline. See the
[training notebook](notebooks/model_training.ipynb) for the Colab workflow.

## Experiments & Results

[Download the results tables and training history](results/README.md).

### Metrics

#### Björkdal pilot

Both models were tested across 17 held-out year pairs and three matched seeds. The Siamese
model’s **+0.0358** macro F1 gain exceeded the prespecified **+0.03** target.

| Metric | Early fusion U-Net | Siamese U-Net |
| --- | ---: | ---: |
| **Macro F1** | **0.6135** | **0.6493** |
| Precision | 0.5705 | 0.6235 |
| Recall | 0.7782 | 0.7559 |
| IoU | 0.4665 | 0.5039 |
| Average precision | 0.6612 | 0.6670 |
| Mean absolute area error (ha) | 80.70 | 46.14 |
| Mean absolute percentage area error (%) | 379.4 | 304.7 |
| GPU forward time per 128 × 128 patch pair (ms) | 1.585 | 2.039 |
| Peak allocated GPU memory (MiB) | 171.4 | 199.3 |

Accuracy and area metrics average year pairs within each seed, then average the three matched
seeds. The evaluator uses average precision to summarize the precision–recall curve and omits
undefined percentage area errors for pairs with zero reference expansion. GPU measurements are
from an NVIDIA Tesla T4.

| Seed | Early fusion macro F1 | Siamese macro F1 | Siamese gain |
| ---: | ---: | ---: | ---: |
| 173 | 0.6345 | 0.6685 | +0.0340 |
| 317 | 0.6045 | 0.6488 | +0.0444 |
| 911 | 0.6014 | 0.6304 | +0.0290 |

#### Satellite imagery and example error maps

![Original 2022 and 2024 Sentinel-2 imagery above the matched early-fusion and Siamese error maps for seed 173](docs/figures/bjorkdal-2022-2024-model-comparison.png)

In this **2022 → 2024** example at **seed 173**, early fusion scored **0.347** F1 and
Siamese scored **0.303**. The example illustrates how the ranking can vary for a single
pair and seed. The full set of per-pair scores and maps is saved in Drive under
`evaluation/final-test/`.

Satellite imagery comes from [EuroMineNet Figure 7(a)](https://presentations.copernicus.org/EGU26/EGU26-13973_supplement.pdf#page=16).
The imagery and reference labels are credited to [Yu et al. (2026), CC BY 4.0](https://doi.org/10.14278/rodare.4656).

#### Whole-mine benchmark

Both architectures scored the same 35 date pairs across five unseen mines. The table averages
defined mine-by-seed expansion F1 and stable-ground false-alarm rates across the three matched
seeds.

| Inputs | Early fusion F1 | Siamese F1 | Early fusion false alarms | Siamese false alarms |
| --- | ---: | ---: | ---: | ---: |
| Optical | 11.98% | 13.75% | 0.26% | 0.34% |
| Optical + texture | 12.30% | 15.28% | 0.40% | 0.22% |
| Optical + radar | 13.99% | **17.72%** | 0.34% | **0.21%** |
| Optical + texture + radar | 13.35% | 14.39% | 0.34% | 0.36% |

#### Training curve

![Björkdal training and validation loss by epoch for early fusion and Siamese at seed 173](docs/figures/bjorkdal-training-loss-seed-173.svg)

The chart uses the epoch histories saved by the two seed-173 pilot runs. Each validation panel
marks the checkpoint selected by minimum validation loss.

### Demo

![Local browser demo showing the early-fusion and Siamese expansion overlays on the same image](site-assets/optical-radar-demo.webp)

The demo shows Bulgaria_3 for 2022–2023 using optical and radar inputs at seed 173. Amber marks
predicted expansion. Imagery from [EuroMineNet, Yu et al. (2026)](https://doi.org/10.14278/rodare.4656),
CC BY 4.0.

The app compares the trained early-fusion and Siamese U-Nets on the same image pair, using each
checkpoint’s frozen validation threshold. From the repository root, with the `training` extra installed:

```bash
.venv/bin/python final-project/web-demo/server.py
```

Open `http://127.0.0.1:8765`. Use **Choose image** to upload an earlier and a later aligned GeoTIFF,
then select a model input configuration and training seed. Use the EuroMineNet band order and value
scaling. For a radar configuration,
include aligned Sentinel-1 VH in dB as band 11 in both files. The app computes the B11 texture band
using the benchmark’s frozen training bounds.

**Compare models** runs inference on localhost and shows each prediction over the later image,
the number of pixels flagged, and the fraction of valid pixels on which the models disagree.

The app discovers matched checkpoint pairs under the Git-ignored `final-project/artifacts/web-demo/whole-mine/`,
which can also be provided with `--benchmark`. This directory uses the [benchmark artifact layout](docs/whole-mine-benchmark.md)
with `split.json`, `prepared/normalization.json`, `evaluation/frozen-evaluation.json`, and the
`run.json` and `best-validation-loss.pt` files at the run paths recorded in the frozen evaluation.

To run the original Björkdal pilot, pass `--manifest final-project/artifacts/web-demo/evaluation/frozen.json`.
The pilot accepts `--normalization`, `--site`, and `--seed` for alternate local artifacts and accepts
10-band optical imagery.

## Discussion

- **Strengths**. At Björkdal, Siamese improved precision and IoU and reduced mean absolute area
  error from 80.70 ha to 46.14 ha. Early fusion had higher recall and a shorter GPU forward time.
- **Limitations**. The pilot covers one mine and lacks an explicit cloud-quality mask. The
  whole-mine benchmark’s best expansion F1 was 17.72%. The two experiments use different splits
  and averaging procedures, so each score describes performance under its own protocol.
- **Insights**. On unseen mines, radar increased Siamese F1 by 3.97 percentage points over
  optical alone. Adding B11 texture to optical plus radar reduced F1 for both architectures.

## Ethical Considerations

- **Geographic bias**. The labeled sites are in Europe. Performance in Philippine mining
  landscapes remains untested.
- **Privacy and attribution**. The study targets land-cover changes using 10 m satellite imagery.
  The EuroMineNet images and labels are attributed to Yu et al. under CC BY 4.0. Preserve that
  attribution and record source-data terms when sharing derived subsets.
- **Misuse**. Predictions estimate visible footprint change. Use human review and independent
  evidence before making decisions about mine operations, compliance, or environmental impact.

### AI Use Disclosure

OpenAI Codex assisted with organizing and editing this report, creating the architecture diagram,
plotting the training curve from saved run histories, checking submission requirements, repairing
documentation links, and packaging existing results. The reported scores come from the project’s
recorded evaluations. The results CSVs preserve the reported precision, and the training-history
CSV comes from the two saved seed-173 run receipts.

## Conclusion

The Siamese U-Net exceeded the Björkdal pilot’s improvement target. Across five unseen mines,
Siamese with optical and radar achieved the highest expansion F1 among the tested configurations.
Future work can evaluate locally annotated Philippine sites and measure how cloud cover, season,
and land cover influence the models’ errors.

## Installation

1. Clone the repository and install from [`requirements.txt`](requirements.txt). Run the
   commands from the repository root with Python 3.10 or later. The requirements file uses the
   training and development dependency groups defined in [`pyproject.toml`](../pyproject.toml).

   ```bash
   git clone https://github.com/fransheeshco/csc173-1s-2026-cejas.git
   cd csc173-1s-2026-cejas
   python3 -m venv .venv
   .venv/bin/python -m pip install -r final-project/requirements.txt
   .venv/bin/pytest
   ```

2. Obtain the imagery from [EuroMineNet](https://doi.org/10.14278/rodare.4656) or use the verified
   Björkdal subset and shared Drive cache described in the
   [preprocessing report](docs/preprocessing-checkpoint.md).
3. Recreate the pilot checkpoints with the [training notebook](notebooks/model_training.ipynb).
   The browser demo uses the checkpoint layout described in [Demo](#demo). For the multi-mine
   runs, follow the [whole-mine benchmark workflow](docs/whole-mine-benchmark.md).

### Prepare data and train

Generate and inspect the immutable temporal plan without any dataset:

```bash
.venv/bin/eurominenet-pilot pairs \
  --output final-project/artifacts/manifests/year_pairs.csv
```

Record local environment and storage readiness:

```bash
.venv/bin/eurominenet-pilot environment \
  --storage-path /path/to/local/data \
  --output final-project/artifacts/readiness/environment.json
```

After obtaining the archive separately, verify and inventory it before extraction:

```bash
.venv/bin/eurominenet-pilot archive verify /path/to/EuroMineNet.zip \
  --output final-project/artifacts/readiness/archive-receipt.json

.venv/bin/eurominenet-pilot archive inventory /path/to/EuroMineNet.zip \
  --output final-project/artifacts/readiness/archive-inventory.json
```

After identifying and extracting only the verified Björkdal site directory:

```bash
.venv/bin/eurominenet-pilot inspect /path/to/EuroMineNet/<verified-site-id> \
  --output final-project/artifacts/manifests/site_inventory.json

.venv/bin/eurominenet-pilot prepare \
  /path/to/EuroMineNet/Sweden_7 \
  final-project/artifacts/prepared/bjorkdal
```

For the low-storage workflow, open
[`notebooks/bjorkdal_preprocessing.ipynb`](notebooks/bjorkdal_preprocessing.ipynb) in
[Google Colab](https://colab.research.google.com/github/fransheeshco/csc173-1s-2026-cejas/blob/main/final-project/notebooks/bjorkdal_preprocessing.ipynb).
It copies the small verified site package from Drive to ephemeral `/content`, verifies its SHA-256,
prepares the 45 temporal pairs, runs leakage and patch-quality assertions, and writes only a
compressed cache plus receipt back to Drive. Re-running the notebook does not require the full
EuroMineNet download.

To package an equivalent prepared directory outside the notebook:

```bash
.venv/bin/eurominenet-pilot package-cache \
  final-project/artifacts/prepared/bjorkdal \
  /path/to/Drive/prepared/bjorkdal-prepared.tar.gz \
  --receipt /path/to/Drive/prepared/bjorkdal-prepared-receipt.json
```

Before a full GPU experiment, open
[`notebooks/model_smoke_test.ipynb`](notebooks/model_smoke_test.ipynb) in Colab. It copies the
verified prepared cache from Drive to ephemeral `/content`, runs the PyTorch-specific tests, and
trains one batch for each architecture. Smoke checkpoints remain ephemeral; only a small receipt is
written back to Drive. The smoke metrics are wiring checks and must not be reported as results.

After the smoke gate passes, use
[`notebooks/model_training.ipynb`](notebooks/model_training.ipynb) with a Colab GPU. It runs one
predeclared model/seed combination at a time, stages patches under ephemeral `/content`, and
atomically saves the latest completed epoch plus the best validation checkpoint to Drive. Re-running
the same model/seed automatically resumes an interrupted job; the test split remains locked.

The prepared directory contains `normalization.json`, `patch_manifest.csv`, and `.npz` patches
partitioned by endpoint split and year pair. Paths under `data/`, `artifacts/`, `outputs/`, and
`checkpoints/` are ignored by Git to prevent accidental commits of imagery and generated binaries.

### Freeze and evaluate the matched comparison

Open [`notebooks/model_evaluation.ipynb`](notebooks/model_evaluation.ipynb) in
[Google Colab](https://colab.research.google.com/github/fransheeshco/csc173-1s-2026-cejas/blob/main/final-project/notebooks/model_evaluation.ipynb)
to freeze the completed runs, evaluate the frozen cohort, or plot saved results. Held-out
evaluation is off by default. Set `SHOW_RESULTS = True` to view a completed evaluation with
`RUN_FINAL_EVALUATION = False`.

From the repository root, freeze the completed runs before opening any future-endpoint scenes.
Include both models for each available predeclared seed. The example freezes a seed-173 cohort.
Run receipts bind the best checkpoint and the training-only normalization by SHA-256. The
manifest also records the validation-selected thresholds, run receipt hashes, and configurations.
Keep the manifest and run directories in the same relative layout if you move them.

```bash
.venv/bin/eurominenet-pilot freeze-evaluation /path/to/prepared /path/to/frozen.json \
  --runs /path/to/runs/early_fusion-seed-173 /path/to/runs/siamese-seed-173
```

The evaluator defaults to the seven validation pairs. Use a fresh output directory each time.

```bash
.venv/bin/eurominenet-pilot evaluate /path/to/Sweden_7 /path/to/prepared \
  /path/to/frozen.json /path/to/validation-results
```

After freezing the final checkpoints and thresholds, run
the same command with a separate output directory and `--split test --allow-test`. The evaluator
checks the frozen cohort before reading any scene, and the held-out split contains 17 pairs.

- Dense inference covers every original scene pixel with edge-aligned 128 × 128 windows at stride
  64. Missing imagery within a model input is filled with the corresponding training band mean.
  Predictions use the arithmetic mean of overlapping sigmoid probabilities. Only pixels valid in
  both dates enter the scores, once per pair.
- The precision–recall summary is scikit-learn average precision, with recall increments weighted by precision. Average
  precision and absolute percentage area error are undefined for pairs without valid reference
  expansion. JSON stores these values as `null` and averages omit them. Area uses 100 m² per pixel.
- The report includes each model, seed, and pair, pair-wise averages across matched seeds, and
  overall averages across each seed's pair macro. The held-out decision uses the Siamese macro F1
  minus early fusion macro F1 with a minimum gain of 0.03. Counts remain available per seed/pair.
- Inference timing is batch forward wall time divided by the number of patch pairs, after a warm-up
  forward pass and with CUDA synchronization. It excludes reading, transfers, and mosaicking.
  Peak CUDA allocation includes the model and live inference tensors. CPU runs report null GPU
  memory. Each error map is a georeferenced, attributed, color-coded GeoTIFF with codes for true
  negatives, true positives, false positives, false negatives, and invalid pixels.

## References

1. Yu et al. (2026). *EuroMineNet: A multitemporal Sentinel-2 benchmark for spatiotemporal
   mining footprint analysis in the European Union (2015–2024).* [Paper](https://doi.org/10.1016/j.isprsjprs.2026.04.046) ·
   [RODARE dataset, CC BY 4.0](https://doi.org/10.14278/rodare.4656) ·
   [Official utilities](https://github.com/AI4RS/EuroMineNet)
2. Ronneberger, Fischer, and Brox (2015). [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597).
3. Daudt, Le Saux, and Boulch (2018). [Fully Convolutional Siamese Networks for Change Detection](https://arxiv.org/abs/1810.08462).
4. Microsoft Planetary Computer. [Sentinel-1 Radiometrically Terrain Corrected collection](https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc).

## GitHub Pages

[View the project site](https://fransheeshco.github.io/csc173-1s-2026-cejas/final-project/) ·
[Project site source](index.html)
