# Final project results

## Björkdal pilot

The early-fusion and Siamese U-Nets were evaluated on 17 year pairs ending in 2023 or 2024,
with matched seeds 173, 317, and 911. Siamese achieved **0.6493 macro F1** versus **0.6135**
for early fusion. The **0.0358** gain exceeded the predeclared **0.03** target.

- [Held-out metrics CSV](bjorkdal-held-out-metrics.csv) and [F1 by seed CSV](bjorkdal-f1-by-seed.csv), transcribed at the precision reported in the [final report](../README.md#björkdal-pilot).
- [Seed-173 training history CSV](bjorkdal-training-history-seed-173.csv) and [training loss chart](../docs/figures/bjorkdal-training-loss-seed-173.svg). The CSV uses one-based epochs and flags the minimum-validation-loss checkpoint for each run.
- [2022–2024 satellite imagery and error maps](../docs/figures/bjorkdal-2022-2024-model-comparison.png), using [EuroMineNet imagery and labels](https://doi.org/10.14278/rodare.4656) under CC BY 4.0.

The [progress report](../progressreport.md#final-held-out-evaluation) documents the metric
aggregation and the Drive location of the full `evaluation.json` and per-pair GeoTIFFs.

## Whole-mine benchmark

Both architectures were evaluated on the same 35 year pairs across five held-out mines. The
reported means use defined mine-by-seed scores across the same three seeds. Siamese with
optical and radar achieved the highest expansion F1 (**17.72%**) and a stable-ground false-alarm
rate of **0.21%**.

- [Whole-mine metrics CSV](whole-mine-metrics.csv), transcribed from the [reported aggregate table](../README.md#whole-mine-benchmark). The CSV columns ending in `_pct` use values on a 0–100 scale.
- [Benchmark workflow](../docs/whole-mine-benchmark.md) and [Colab notebook](../notebooks/whole_mine_benchmark_colab.ipynb).
- [Optical-plus-radar app screenshot](../site-assets/optical-radar-demo.webp) and [local demo instructions](../README.md#demo).

The benchmark scorer produces `comparison.json` with per-mine and per-seed results. The
packaged CSV contains the published aggregate values. A copy of `comparison.json` was unavailable
in the local checkout when this package was prepared.
