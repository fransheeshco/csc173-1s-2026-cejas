# EuroMineNet Björkdal Pilot

This directory implements the data foundation described in [`proposal.md`](proposal.md) for a
single-site, future-endpoint evaluation of visible mining-footprint expansion. The full 18.4 GB
EuroMineNet archive is not stored locally or in Git. A verified, site-only Björkdal package is kept
in Google Drive and staged temporarily into Colab when preprocessing is run.

## Final held-out results

Both models were trained with seeds **173, 317, and 911**. The checkpoints and thresholds selected
on 2022 validation data were frozen before evaluation on the **17 year pairs ending in 2023 or
2024**. Siamese reached **0.6493 macro F1**, compared with **0.6135** for early fusion. The
**+0.0358** gain met the proposal’s **+0.03** criterion for this
single-site pilot.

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

### Satellite imagery and example error maps

![Original 2022 and 2024 Sentinel-2 imagery above the matched early-fusion and Siamese error maps for seed 173](docs/figures/bjorkdal-2022-2024-model-comparison.png)

In this **2022 → 2024** example at **seed 173**, early fusion scored **0.347** F1 and
Siamese scored **0.303**. The example illustrates how the ranking can vary for a single
pair and seed. The full set of per-pair scores and maps is saved in Drive under
`evaluation/final-test/`.

Satellite imagery comes from [EuroMineNet Figure 7(a)](https://presentations.copernicus.org/EGU26/EGU26-13973_supplement.pdf#page=16).
The imagery and reference labels are credited to [Yu et al. (2026), CC BY 4.0](https://doi.org/10.14278/rodare.4656).

## Current stage

The pipeline now provides:

- the fixed 45 ordered year pairs and endpoint-year split (21 train, 7 validation, 17 test);
- structured archive size, MD5, and ZIP verification against the RODARE record;
- central-directory inventory without extracting the 18.4 GB archive;
- evidence-producing spatial ranking of anonymous Swedish site folders;
- a local/Colab environment and storage readiness report;
- annual GeoTIFF discovery and image/label/co-registration checks;
- streaming 10-band normalization statistics using only 2015-2021 inputs;
- the addition-only target `M_later AND NOT M_earlier` (contraction is not positive change);
- deterministic 128 × 128 windows at stride 64 with explicit edge coverage;
- invalid/no-data filtering, positive-patch retention, and seeded negative sampling;
- compressed patch files and a coordinate-rich CSV manifest for later reconstruction.
- a reproducible Colab preprocessing notebook and deterministic, checksummed Drive cache archive;
- proposal-defined shared-encoder Siamese and matched early-fusion ResNet-18 U-Nets;
- symmetric pretrained initialization for the early-fusion temporal halves;
- synchronized pair augmentation, masked BCE-Dice loss, and training-only class weighting;
- validation-loss early stopping and validation-only decision-threshold selection;
- an explicit loader guard that locks the test partition until final evaluation;
- a Colab smoke notebook that keeps patches and checkpoints off the local device; and
- a shared dense evaluator that verifies frozen inputs and writes pair-level results and maps.

The acquisition and identity procedure is documented in
[`docs/acquisition-readiness.md`](docs/acquisition-readiness.md). Björkdal is now verified as
`Sweden_7`; this is evidence-backed rather than inferred from the benchmark split lists.
The first full preprocessing run is recorded in
[`docs/preprocessing-checkpoint.md`](docs/preprocessing-checkpoint.md): 2,060 selected patches were
packaged into a verified 495.9 MB Drive cache.
The model definitions and experiment controls are recorded in
[`docs/modeling-and-training.md`](docs/modeling-and-training.md).
The first Colab model smoke gate is recorded in
[`docs/model-smoke-checkpoint.md`](docs/model-smoke-checkpoint.md); both architectures completed
without accessing the held-out test split.

## Dataset assumptions and limitations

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

## Setup and checks

From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/pytest
```

Install the model-training stack only where it is needed:

```bash
.venv/bin/python -m pip install -e '.[training,dev]'
```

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
[Google Colab](https://colab.research.google.com/github/fransheeshco/csc173-1s-2026-cejas/blob/development-branch/final-project/notebooks/bjorkdal_preprocessing.ipynb).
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

## Freeze and evaluate the matched comparison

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

After the final checkpoints and thresholds are frozen and held-out access is approved, run
the same command with a separate output directory and `--split test --allow-test`. The evaluator
checks the frozen cohort before reading any scene, and the held-out split contains 17 pairs.

- Dense inference covers every original scene pixel with edge-aligned 128 × 128 windows at stride
  64. Missing imagery within a model input is filled with the corresponding training band mean.
  Predictions use the arithmetic mean of overlapping sigmoid probabilities. Only pixels valid in
  both dates enter the scores, once per pair.
- PR-AUC is scikit-learn average precision, with recall increments weighted by precision. Average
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

## Provenance

- Dataset record: [RODARE DOI 10.14278/rodare.4656](https://doi.org/10.14278/rodare.4656)
- Official utilities: [AI4RS/EuroMineNet](https://github.com/AI4RS/EuroMineNet)
- Dataset license: Creative Commons Attribution 4.0

The proposal contains the full paper and dataset citations. Preserve the original files and their
attribution when creating any derived subset or figure.
