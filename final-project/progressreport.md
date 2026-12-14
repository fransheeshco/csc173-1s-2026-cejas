# CSC173 final project progress report

- **Student** Francis Nelson M. Cejas, 2023-1209
- **Audit date** 14 December 2026 (Asia/Manila)
- **Project** Siamese U-Net for Detecting Surface-Mine Expansion at the Björkdal Gold Mine from Multitemporal Sentinel-2 Imagery: A Pilot Study
- **Training source** GitHub `main` at [`8976d99`](https://github.com/fransheeshco/csc173-1s-2026-cejas/commit/8976d99b317fd068baa82e2e171be55462d34688)

The pilot completed all six formal training runs and the frozen 2023–2024 evaluation. Across
17 held-out year pairs and three matched seeds, Siamese achieved **0.6493 macro F1** and early
fusion achieved **0.6135**. The **+0.0358** gain met the proposal’s **+0.03** decision
criterion for Björkdal. Data-quality documentation and a broader review of what caused the mapped
errors remain open. [Proposal](proposal.md) · [Results and comparison figure](README.md#final-held-out-results)

## Progress against the proposal

| Status | Proposal commitments and evidence |
| --- | --- |
| **Completed** | Verified the Björkdal subset, derived addition-only targets for all 45 year pairs, and produced the checksummed 2,060-patch cache. [Acquisition record](docs/acquisition-readiness.md) · [Preprocessing record](docs/preprocessing-checkpoint.md) |
| **Completed** | Implemented both ResNet-18 U-Nets and passed the Colab GPU preflight, including synthetic checkpoint recovery. [Modeling contract](docs/modeling-and-training.md) · [Resume tests](tests/test_training_resume.py) |
| **Completed** | Trained both models with seeds 173, 317, and 911. Froze the six best-validation-loss checkpoints and their validation-selected thresholds before final evaluation. [Training notebook](notebooks/model_training.ipynb) · [Evaluation notebook](notebooks/model_evaluation.ipynb) |
| **Completed** | Ran the shared dense evaluator on 17 held-out year pairs and saved all 102 per-run error maps, metrics, compute measurements, and a presentation figure. [Shared evaluator](src/eurominenet_pilot/evaluation.py) · [Comparison figure](docs/figures/bjorkdal-2022-2024-model-comparison.png) |
| **Partially documented** | Raster-grid checks and one visual site-identity quicklook are recorded. Exact TIFF band order and representative cross-year alignment overlays have no confirmation in the project records. [Raster validation](src/eurominenet_pilot/io.py) · [Dataset assumptions](README.md#dataset-assumptions-and-limitations) |
| **Pending analysis** | Extend the qualitative review beyond the published example. The subset has no separate cloud-quality layer, and the label GeoTIFFs lack georeferencing. [Proposal](proposal.md) · [Preprocessing record](docs/preprocessing-checkpoint.md) |

## Data and methodology

EuroMineNet provides annual Sentinel-2 images and expert-verified mining-footprint masks for 2015–2024. The proposal records 51,330 samples from 133 European mines, with ten bands at a nominal 10 m resolution after resampling. The 18.4 GB archive is released under CC BY 4.0 and has published MD5 `dce6d4663148e5c5ffd630c0683d828a`. The acquisition workflow checks the archive size, MD5, and ZIP signature and preserves the original Björkdal site files. [EuroMineNet paper](https://doi.org/10.1016/j.isprsjprs.2026.04.046) · [RODARE dataset](https://doi.org/10.14278/rodare.4656) · [Official utilities](https://github.com/AI4RS/EuroMineNet) · [Acquisition record](docs/acquisition-readiness.md)

The acquisition record identifies **`Sweden_7`** as the only candidate raster containing the cited Björkdal mine point, about 0.57 km from the raster centroid. An RGB and footprint quicklook confirmed the spatial match. The ten annual images share an 802 × 313 grid in EPSG:4326. The labels lack CRS and geotransform metadata, so the code relies on the paired pixel grids and matching dimensions. Labels with explicit georeferencing must match the imagery. The configured band order `B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12` still needs confirmation against publisher metadata. [Site configuration](configs/bjorkdal.json) · [Raster validation](src/eurominenet_pilot/io.py) · [Preprocessing record](docs/preprocessing-checkpoint.md)

Each publisher-supplied mask `M_y` marks the visible mining footprint in one year. The pilot derives a separate target for each earlier–later pair using `E(a,b) = M_b AND NOT M_a`. Class 1 is background that becomes annotated mining footprint. Persistent footprint, persistent background, and contraction are class 0. This definition captures visible additions between observations, including disturbed areas and surface facilities. Conclusions apply to within-site future-year transfer at Björkdal. The annotations provide no basis for dating excavation within an interval or drawing conclusions about legal compliance, environmental impacts, or Philippine mines. [Proposal](proposal.md) · [Target code](src/eurominenet_pilot/targets.py)

| Partition | Later year | Pairs | Selected patches |
| --- | --- | ---: | ---: |
| Train | 2016–2021 | 21 | 980 |
| Validation | 2022 | 7 | 336 |
| Test | 2023–2024 | 17 | 744 |
| **Total** | | **45** | **2,060** |

Entire pairs and their overlapping windows stay in one partition. Earlier observations and geography recur across partitions. Normalization uses only valid imagery from 2015–2021, and the BCE positive-class weight uses only valid training pixels. The training code constructs only train and validation loaders. The training receipts record `test_split_accessed: false` for all six runs. The final evaluator opens original held-out scenes through a separate, explicit opt-in. [Split code](src/eurominenet_pilot/splits.py) · [Preparation code](src/eurominenet_pilot/prepare.py) · [Dataset loader](src/eurominenet_pilot/dataset.py) · [Loss code](src/eurominenet_pilot/losses.py)

Preprocessing uses **128 × 128 patches at stride 64**, adds edge windows, and records each pair and pixel window in the manifest. It rejects windows above 20% invalid pixels, retains eligible positives, and selects negatives per pair, with a seeded cap of three per positive and an allowance of one when a pair has negatives but no positives. The cache has 1,540 positive and 520 negative patches. The maximum recorded invalid fraction was 0.0 among selected windows. The validity check uses Rasterio masks, NoData handling, and finite values. Clouds, snow, shadows, seasonal changes, and residual misregistration can still affect results. [Preparation code](src/eurominenet_pilot/prepare.py) · [Tiling code](src/eurominenet_pilot/tiling.py) · [Preprocessing record](docs/preprocessing-checkpoint.md)

## Models and training settings

- **Siamese U-Net** fine-tunes one shared ImageNet-pretrained ResNet-18 and trains a newly initialized decoder and output head. It concatenates earlier and later features in order at five scales and decodes them into one addition logit per pixel. The 10-band stem maps RGB filters to B4, B3, and B2, and initializes the remaining bands from the mean RGB filter. The smoke run recorded 22,326,433 trainable parameters. [Model code](src/eurominenet_pilot/models.py) · [Smoke record](docs/model-smoke-checkpoint.md)
- **Early-fusion U-Net** stacks the earlier ten bands before the later ten bands. Its ResNet-18 stem uses the same 10-band initialization in both halves at half scale. The smoke run recorded 19,187,489 trainable parameters. [Model code](src/eurominenet_pilot/models.py) · [Smoke record](docs/model-smoke-checkpoint.md)
- **Shared settings** are seeds 173, 317, and 911, AdamW at learning rate `3e-4` and weight decay `1e-4`, batch size 8 with two-step gradient accumulation, CUDA mixed precision, and up to 40 epochs with patience 7 on validation loss. Both models use equally weighted masked BCE and soft Dice. Training applies the same flips and quarter-turn rotations to both images, the target, and the validity mask. The proposal names Albumentations. The current loader implements the specified transforms with NumPy. The best validation-loss checkpoint is reloaded for an F1 threshold sweep from 0.05 to 0.95 in steps of 0.05. Ties favor the threshold closest to 0.50. [Training settings](configs/training.json) · [Dataset loader](src/eurominenet_pilot/dataset.py) · [Training code](src/eurominenet_pilot/training.py) · [Metrics code](src/eurominenet_pilot/metrics.py)

## Verification and completed training

The first Colab smoke run completed one training and validation batch per model. A later preflight
failed with an outer subprocess error, and its underlying traceback was unavailable. The updated
checkpoint loader restores the CPU RNG state from a CPU tensor and recovers an interruption during
best-checkpoint promotion. The revised synthetic Colab preflight passed **11 tests on a Tesla T4**
with PyTorch `2.14.1+cu130`, including CUDA checkpoint save and resume. The local fixture suite
passed **41 tests**. The six formal training receipts record uninterrupted CUDA training.
[Smoke record](docs/model-smoke-checkpoint.md) · [Training code](src/eurominenet_pilot/training.py) · [Resume tests](tests/test_training_resume.py)

All six execution receipts name source commit `8976d99` and the same prepared-cache SHA-256,
`5bbe2175b8d4c6ade49418bdb9b2ce545369d67d35c469d140f76c752b5946cb`.
Each model-and-seed folder in Drive under `EuroMineNet-Bjorkdal/acquisition-v1/runs/` contains the
best checkpoint, latest epoch state, `run.json`, and `execution-receipt.json`. The training receipts
match the hashes in `evaluation/frozen.json`. The evaluator recorded the same manifest SHA-256,
`1dd729419c42eda44f5ee0ab94e3bdae5e891e4807d8d35e51d6c44c5c9734d3`.
[Prepared-cache record](docs/preprocessing-checkpoint.md) · [Training notebook](notebooks/model_training.ipynb) · [Evaluation notebook](notebooks/model_evaluation.ipynb)

| Model | Seed | Completed epochs | Best epoch | Validation threshold | Validation F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early fusion | 173 | 11 | 4 | 0.90 | 0.6911 |
| Early fusion | 317 | 12 | 5 | 0.90 | 0.7003 |
| Early fusion | 911 | 13 | 6 | 0.90 | 0.7114 |
| Siamese | 173 | 12 | 5 | 0.95 | 0.7169 |
| Siamese | 317 | 10 | 3 | 0.85 | 0.7075 |
| Siamese | 911 | 10 | 3 | 0.90 | 0.6673 |

Best epoch is shown using one-based numbering. The receipts use zero-based `best_epoch` values.
The thresholds and F1 values above come from the 2022 validation split.

## Final held-out evaluation

Both models ran on the same original scenes on an **NVIDIA Tesla T4** with mixed precision, batch
size 8, and 128 × 128 windows at stride 64. The evaluator averages sigmoid probabilities in
overlapping windows, applies the frozen threshold for each run, and counts each jointly valid
pixel once. Area uses the proposal’s 100 m² per pixel. Average precision and percentage area error
are reported only where the reference contains valid expansion. Metrics average pairs within each
seed, then average the three seeds. Timing measures the warmed-up GPU forward pass per patch
pair, and memory is the maximum allocation recorded across the evaluated pairs and seeds.
[Evaluation method](README.md#freeze-and-evaluate-the-matched-comparison) · [Reconstruction code](src/eurominenet_pilot/reconstruction.py)

| Metric | Early fusion U-Net | Siamese U-Net |
| --- | ---: | ---: |
| **Macro F1** | **0.6135** | **0.6493** |
| Precision | 0.5705 | 0.6235 |
| Recall | 0.7782 | 0.7559 |
| IoU | 0.4665 | 0.5039 |
| Average precision (PR-AUC summary) | 0.6612 | 0.6670 |
| Mean absolute area error (ha) | 80.70 | 46.14 |
| Mean absolute percentage area error (%) | 379.4 | 304.7 |
| GPU forward time per 128 × 128 patch pair (ms) | 1.585 | 2.039 |
| Peak allocated GPU memory (MiB) | 171.4 | 199.3 |

| Seed | Early fusion macro F1 | Siamese macro F1 | Siamese gain |
| ---: | ---: | ---: | ---: |
| 173 | 0.6345 | 0.6685 | +0.0340 |
| 317 | 0.6045 | 0.6488 | +0.0444 |
| 911 | 0.6014 | 0.6304 | +0.0290 |

Siamese had higher precision and IoU and lower absolute area error overall. Its recall was lower,
and its forward pass used more time and peak GPU memory. Small reference expansion areas can
produce large percentage area errors. The endpoint breakdown shows where the net F1 gain came
from.

| Later year | Year pairs | Early fusion F1 | Siamese F1 |
| ---: | ---: | ---: | ---: |
| 2023 | 8 | 0.7466 | 0.7300 |
| 2024 | 9 | 0.4951 | 0.5775 |

The published **2022 → 2024, seed 173** figure shows the original Sentinel-2 panels above the
matching maps. Early fusion scored **0.347** F1 and Siamese scored **0.303** for that run and pair.
Early fusion correctly detected 2,755 expansion pixels and flagged
10,029 false alarms. Siamese correctly detected 2,617
and flagged 11,549 false alarms. These counts explain the ranking in
the illustrated pair. The final criterion uses the full matched comparison.
[Comparison figure](docs/figures/bjorkdal-2022-2024-model-comparison.png) · [Satellite imagery source](https://presentations.copernicus.org/EGU26/EGU26-13973_supplement.pdf#page=16)

The full `evaluation.json` and the six folders of color-coded GeoTIFFs are saved in Drive under
`EuroMineNet-Bjorkdal/acquisition-v1/evaluation/final-test/`. The [evaluation notebook](notebooks/model_evaluation.ipynb)
can display those results with the held-out evaluation switch off.

## Remaining work and study limitations

1. **Finish data-quality documentation.** Confirm the exact ordering of the 10 TIFF channels
   from authoritative metadata and record cross-year alignment overlays for representative
   development pairs. Record any discrepancy and its implications for interpreting the frozen
   results. [Dataset assumptions](README.md#dataset-assumptions-and-limitations)
2. **Extend the qualitative error analysis.** Inspect additional held-out maps for false alarms
   and missed expansion around mine boundaries, tailings, vegetation, water, roads, and shadows.
   The published figure documents one matched example. [Proposal](proposal.md) · [Comparison figure](docs/figures/bjorkdal-2022-2024-model-comparison.png)
3. **Carry the limitations into the final write-up.** There is no independent cloud-quality layer
   in the retained data. The label TIFFs rely on paired pixel dimensions because they lack their own
   CRS and geotransform. The results measure future-year performance at Björkdal against the
   benchmark labels. [Preprocessing record](docs/preprocessing-checkpoint.md) · [Proposal](proposal.md)
