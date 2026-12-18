# Björkdal input comparison

The annual Sentinel-1 check passed for **all 45 EuroMineNet year pairs**. Each pair has 251,026 jointly valid pixels and passes the existing validity rule in all 48 candidate windows. Patch preparation selected the same 2,060 patch IDs in each configuration, with 980 training, 336 validation, and 744 held-out patches.

| Year | Radar overpasses | Valid VH pixels |
| --- | ---: | ---: |
| 2015 | 8 | 251,026 |
| 2016 | 9 | 251,026 |
| 2017 | 20 | 251,026 |
| 2018 | 19 | 251,026 |
| 2019 | 20 | 251,026 |
| 2020 | 20 | 251,026 |
| 2021 | 21 | 251,026 |
| 2022 | 8 | 251,026 |
| 2023 | 10 | 251,026 |
| 2024 | 8 | 251,026 |

## Radar and texture

Use June–September Sentinel-1 IW acquisitions with VV and VH on descending relative orbit 95. This season follows the EuroMineNet optical selection window. The [Planetary Computer Sentinel-1 RTC collection](https://planetarycomputer.microsoft.com/dataset/sentinel-1-rtc) supplies terrain-corrected VH power. The builder reads only the blocks required to align the imagery to the exact EuroMineNet grid. It combines slices from the same overpass, calculates a per-pixel median in linear power, and expresses the result in dB. It requires three valid overpasses per usable radar pixel. Band 2 of each radar GeoTIFF records the actual observation count. The scene IDs, composite SHA-256 hashes, and per-pair coverage are recorded in `coverage.json`.

The texture feature is B11 SWIR GLCM contrast over a 5 × 5 window. It uses 32 levels with clipping bounds fit at the 2nd and 98th percentiles of the valid 2015–2021 pixels. Contrast pools valid one-pixel neighbor pairs across four directions. Border windows use the available in-image pairs.

The four Siamese U-Net configurations use the same annual labels, valid pixels, sampling, seeds, and optimization settings. Added input weights start at zero so the pretrained optical response and decoder initialization match the optical-only run. Each run selects its checkpoint and threshold on 2022 validation data. Coverage is based on GeoTIFF validity and radar observation counts. EuroMineNet supplies annual optical rasters without per-pixel cloud quality in the site package, and its June–September window provides an approximate seasonal match for the radar composites. [EuroMineNet methods](https://www.sciencedirect.com/science/article/pii/S092427162600225X)

## Reproduce

Run from the repository root with the training dependencies installed. Use the verified, complete `Sweden_7` directory from the raw-site archive.

```bash
pilot_root=final-project/artifacts/input-comparison
site_root=/path/to/Sweden_7

.venv/bin/python -m eurominenet_pilot.radar "$site_root" "$pilot_root/radar"
.venv/bin/python -m eurominenet_pilot.input_comparison \
  "$site_root" "$pilot_root/radar" "$pilot_root/stacks"

for variant in optical optical-texture optical-radar optical-texture-radar; do
  .venv/bin/eurominenet-pilot prepare \
    "$pilot_root/stacks/$variant" "$pilot_root/prepared/$variant" \
    --config "$pilot_root/stacks/$variant/site.json"
  for seed in 173 317 911; do
    .venv/bin/python -m eurominenet_pilot.input_experiment "$pilot_root" \
      fit "$variant" --seed "$seed"
  done
done

.venv/bin/python -m eurominenet_pilot.input_experiment "$pilot_root" \
  score --split test --allow-test
```

Add `--smoke` to a fit to verify one training and validation batch. Smoke artifacts use a separate directory. Completed epochs can be resumed with the same fit command. The fitted comparison freezes all four sets of runs before dense scoring and checks that the evaluated seeds, pairs, and masks match. It writes macro metrics and F1 differences from the optical baseline to `evaluation/test/comparison.json`. Stable-ground false-positive area counts pixels flagged for expansion whose reference footprint state agrees across the two dates.
