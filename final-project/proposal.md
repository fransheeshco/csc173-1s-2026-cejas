# CSC173 Deep Computer Vision Project Proposal

**Student:** Francis Nelson M. Cejas, 2023-1209
**Date:** 4 December 2026

## 1. Project Title

**Siamese U-Net for Detecting Surface-Mine Expansion at the Björkdal Gold Mine from Multitemporal Sentinel-2 Imagery: A Pilot Study**

## 2. Problem Statement

Detecting mine expansion from satellite imagery requires distinguishing real land-surface change from seasonal variation, clouds, shadows, and other exposed ground. This project will conduct a site-specific pilot study at the **Björkdal Gold Mine in Västerbotten County, Sweden**, using annual Sentinel-2 imagery and expert-verified mine-footprint masks from 2015 to 2024. A Siamese U-Net will compare two observation years and directly segment pixels that changed from background to visible mining footprint. The pilot will test the technical feasibility of the change-detection methodology intended for the thesis *A Persistence-Aware Deep Learning Model for Dating Surface-Mine Expansion in the Philippines from Sentinel-2*; results from one Swedish mine will not be presented as evidence of Philippine generalization.

## 3. Objectives

- Develop a **Siamese U-Net** that accepts two co-registered Sentinel-2 images from different years and predicts a binary surface-mine expansion mask.
- Construct expansion ground truth for each image pair from EuroMineNet's annual masks, where an expansion pixel is background at the earlier date and mining footprint at the later date.
- Implement a reproducible pipeline for band normalization, bitemporal pair creation, patch extraction, augmentation, model training, validation, reconstruction, and evaluation.
- Evaluate future-year performance at one specific site by training on pairs ending in 2016-2021, validating on pairs ending in 2022, and testing on pairs ending in 2023-2024.
- Compare the Siamese U-Net with a matched early-fusion U-Net baseline using the same data, loss, training budget, and evaluation code.
- Measure pixel-level expansion precision, recall, F1, Intersection over Union (IoU), area-estimation error, and inference time. The pilot will support the Siamese design if it improves expansion F1 by at least 0.03 over the baseline; this is a predeclared decision rule, not an expected result stated as fact.

## 4. Dataset Plan

- **Dataset:** [EuroMineNet on RODARE](https://doi.org/10.14278/rodare.4656), with preprocessing and dataset utilities in the [official EuroMineNet repository](https://github.com/AI4RS/EuroMineNet).
- **Public availability:** The dataset is an open 18.4 GB download released under CC BY 4.0. Its published MD5 checksum is `dce6d4663148e5c5ffd630c0683d828a`.
- **Full-dataset contents:** EuroMineNet contains 51,330 Sentinel-2 samples from 133 European mining sites. It provides annual imagery and expert-verified binary mining-footprint annotations from 2015 to 2024. Ten Sentinel-2 bands are supplied at a common 10 m pixel resolution after resampling.
- **Pilot site:** **Björkdal Gold Mine, Sweden**, approximately 28 km northwest of Skellefteå. EuroMineNet explicitly uses Björkdal as a qualitative case for cross-temporal mine-footprint monitoring, confirming that the site and its annual annotations are included in the benchmark.
- **Input:** A pair of aligned 10-band Sentinel-2 observations, `(I_a, I_b)`, where `a < b` and both years are between 2015 and 2024.
- **Target class:** Binary change segmentation:

  - `0 = no newly visible mining expansion`
  - `1 = background-to-mining expansion`

  For annual footprint masks `M_a` and `M_b`, the target expansion mask is:

  ```text
  E(a,b) = M_b AND NOT M_a
  ```
- **Pair generation:** Ten annual observations produce 45 possible ordered year pairs. The pilot will use all valid pairs while enforcing an endpoint-year split:

  - Training: all pairs whose later year is 2016-2021
  - Validation: all pairs whose later year is 2022
  - Test: all pairs whose later year is 2023 or 2024

  This prevents future endpoint labels from entering training. Because all observations come from one mine, the study evaluates future-year transfer within Björkdal rather than geographic generalization to a new mine.
- **Preprocessing:** Verify the archive checksum; preserve the original files; normalize each band using training-years-only statistics; and tile aligned images and masks into 128 × 128 patches with a 64-pixel stride. Identical flips and rotations will be applied to both dates and the target mask. Patch coordinates and year pairs will be recorded so predictions can be reconstructed into a site-level map.
- **Sampling:** Retain all expansion-positive patches and sample background-only patches at a controlled ratio. Spatially overlapping patches from the same year pair will remain in only one partition. Cloud- or no-data-dominated patches will be excluded using a documented threshold.
- **Citation and license:** The project will cite both the EuroMineNet paper and RODARE dataset record and will retain CC BY 4.0 attribution for all derived subsets and figures.

## 5. Technical Approach

- **Architecture sketch:**

  ```text
  Earlier Sentinel-2 image I_a ─> shared ResNet-18 ─> features F_a ─┐
                                                                    ├─> ordered concatenation
  Later Sentinel-2 image I_b   ─> shared ResNet-18 ─> features F_b ─┘   [F_a, F_b] at each scale
                                                                           │
                                                                           v
                                                                     U-Net decoder
                                                                           │
                                                                           v
                                                           binary addition probability map
  ```
- **Siamese U-Net:** Two branches process the earlier and later annual image stacks using a single **ResNet-18 encoder with shared weights**. At every encoder scale, the earlier feature map will be concatenated before the corresponding later feature map: `[F_a, F_b]`. The paired multiscale features and U-Net skip connections will feed the decoder, which will output one mine-footprint addition score per pixel. Absolute feature differencing will not be used in the Siamese network so that the pilot matches the thesis architecture.
- **Encoder initialization:** Start from an ImageNet-pretrained ResNet-18. Map its pretrained RGB filters to Sentinel-2 bands B4, B3, and B2. Initialize the remaining Sentinel-2 input-channel filters using the mean of the pretrained RGB filters. Fine-tune the encoder and train the fusion, decoder, and output layers from newly initialized weights.
- **Baseline:** The early-fusion U-Net will stack the earlier 10-band observation before the later 10-band observation, producing an ordered 20-channel input to a ResNet-18 U-Net. Both models will use the same patch set, augmentations, loss, optimizer, epoch limit, early-stopping rule, and GPU budget.
- **Loss function:** A weighted sum of binary cross-entropy and soft Dice loss will address the severe imbalance between unchanged and expansion pixels. Class weights will be calculated only from the training partition.
- **Training:** AdamW optimizer, mixed-precision training, validation-loss early stopping, and a fixed maximum epoch count. Each configuration's binary decision threshold will be selected using validation addition F1 and then kept fixed during testing. The final hyperparameters will be recorded rather than changed after examining test performance. At least three random seeds will be run if Colab time permits.
- **Evaluation:**

  - Expansion precision, recall, F1, IoU, and area under the precision-recall curve
  - Absolute and percentage error in estimated expanded area, converted from pixels using the dataset's 10 m resolution
  - Inference time per 128 × 128 pair and peak GPU memory
  - Results reported separately for each held-out pair ending in 2023 or 2024, followed by macro averages
  - Site-level qualitative maps showing true positives, false positives, and false negatives
- **Error analysis:** Visually inspect errors around pit boundaries, tailings or waste areas, vegetation, water, roads, shadows, and possible rehabilitation. The model detects changes in the annotated visible mining footprint; it does not determine legal compliance, pollution, biodiversity loss, or the physical date on which excavation began.
- **Framework:** Python, PyTorch, Rasterio/GDAL, NumPy, Albumentations, scikit-learn, and Matplotlib. Training configurations and random seeds will be stored with the code.
- **Hardware:** Google Colab with a T4 or L4 GPU. Mixed precision, small batches, and gradient accumulation will control memory use.

### Project timeline

- **4 December 2026.** Defined the Björkdal pilot, the early-fusion baseline, and the target gain of 0.03 macro F1 for the Siamese model.
- **7–8 December.** Verified the Björkdal inputs, prepared the 2,060-patch cache, implemented both U-Nets, and checked that they could train in Colab. [Preprocessing record](docs/preprocessing-checkpoint.md) · [Colab smoke test](docs/model-smoke-checkpoint.md)
- **By 14 December.** Completed six matched training runs, froze the checkpoints and thresholds, and evaluated both models on 17 held-out year pairs. [Pilot progress and results](progressreport.md#final-held-out-evaluation)
- **By 18 December.** Completed the follow-up benchmark across 24 runs and five held-out mines, documented the optical, texture, and radar comparisons, and prepared the final report and browser demo. [Whole-mine results](results/README.md#whole-mine-benchmark) · [Final report and demo](README.md#demo)

## 6. Expected Challenges & Mitigations

- **Challenge: One mine provides limited independent training diversity.****Mitigation:** Use all valid bitemporal combinations from 2015-2022 for development, apply conservative augmentation, initialize the encoder from pretrained weights, and state that the experiment is a feasibility case study rather than a general mine detector.
- **Challenge: Expansion pixels are sparse compared with unchanged background.****Mitigation:** Use BCE-Dice loss, retain every positive patch, control the negative-patch ratio, report precision-recall metrics, and avoid misleading overall accuracy.
- **Challenge: Multiple year pairs contain the same geographic area, creating temporal dependence.****Mitigation:** Split by later endpoint year, calculate normalization statistics only from training years, never tune on 2023-2024, report results by pair, and describe the estimates as within-site rather than independent cross-site performance.
- **Challenge: Small spatial misregistration can create false boundary changes.****Mitigation:** Use the benchmark's co-registered imagery, verify alignment visually before training, apply no independent geometric augmentation to either image, and include boundary-focused error analysis.
- **Challenge: Clouds, snow, shadows, water, and seasonal vegetation may resemble change.****Mitigation:** Exclude heavily obscured patches using a fixed documented rule, use multispectral bands rather than RGB alone, and inspect false positives by surface type.
- **Challenge: The mine includes both open-pit-related surface features and underground operations, so footprint change is not identical to pit expansion.****Mitigation:** Use the term **visible mining-footprint expansion**, follow EuroMineNet's annotation definition, and avoid interpreting every detected change as new open-pit excavation.
- **Challenge: Swedish conditions differ from tropical Philippine mining sites.****Mitigation:** Limit conclusions to the Björkdal pilot. The later thesis must independently annotate or validate Philippine mines and test domain adaptation or fine-tuning before making local performance claims.
- **Challenge: The complete 18.4 GB archive and two-branch 10-band model may strain Colab storage and memory.**
  **Mitigation:** Extract only the Björkdal subset after verifying the archive, cache preprocessed patches, use mixed precision, reduce the batch size, and use gradient accumulation while retaining the specified ResNet-18 architecture.

## References

Yu, W., Nwazelibe, V., Ma, X., Zhang, X., Gloaguen, R., Zhu, X. X., & Ghamisi, P. (2026). EuroMineNet: A multitemporal Sentinel-2 benchmark for spatiotemporal mining footprint analysis in the European Union (2015-2024). *ISPRS Journal of Photogrammetry and Remote Sensing, 237*, 409-425. https://doi.org/10.1016/j.isprsjprs.2026.04.046

Yu, W., Nwazelibe, V. C., Ma, X., Zhang, X., Gloaguen, R., Zhu, X. X., & Ghamisi, P. (2026). *EuroMineNet: A multitemporal Sentinel-2 benchmark for spatiotemporal mining footprint analysis in the European Union (2015-2024)* [Dataset]. RODARE. https://doi.org/10.14278/rodare.4656

Alkane Resources. (2026). *Björkdal: Underground gold mine with open-pit resources in Northern Sweden*. https://alkres.com/projects/bjorkdal/
