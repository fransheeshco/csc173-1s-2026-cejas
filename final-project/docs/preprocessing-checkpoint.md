# Björkdal preprocessing checkpoint

This checkpoint records the first complete execution of the proposal-defined preprocessing
pipeline. It is a derived-data cache, not a replacement for the preserved raw-site package.

## Reproducibility record

- executed: 7 December 2026 in Google Colab (Python 3.13);
- source code: commit `171dac7` on `development-branch`;
- notebook: `notebooks/bjorkdal_preprocessing.ipynb`;
- raw input: verified `Sweden_7` package, SHA-256
  `8e9672b13403c4a5d1144f4c0fabe628b6e2e222e93c565b1f040144a5cea846`;
- raster: 802 × 313 pixels, 10 bands, EPSG:4326;
- normalization inputs: 2015–2021 only;
- temporal pairs: 21 train, 7 validation, 17 test;
- selected patches: 2,060 total (980 train, 336 validation, 744 test);
- class sampling: 1,540 positive patches and 520 negative patches;
- maximum recorded invalid fraction: 0.0;
- prepared source files: 2,062 files, 499,472,853 bytes;
- cache archive: 495,891,354 bytes;
- cache SHA-256: `5bbe2175b8d4c6ade49418bdb9b2ce545369d67d35c469d140f76c752b5946cb`;
- Drive copy checksum match: verified.

Durable Drive artifacts:

- [prepared patch cache](https://drive.google.com/file/d/1yOkGpzVtiesopGV1xY41nLIx_4lIbA0R/view)
- [prepared-cache receipt](https://drive.google.com/file/d/1oFHD-qAc6V4JD4WGrF5YHw9o53xvA8pD/view)

## Interpretation boundary

The zero invalid-pixel fraction means the selected windows passed the Rasterio validity, NoData,
and finite-value checks. It does not establish that every window is cloud-free because the package
does not include a cloud-quality layer. Labels lack their own CRS and geotransform and were accepted
only through dimension-aligned paired pixel grids. The 2023–2024 test patches have been prepared but
must remain untouched during architecture selection, training, and threshold tuning.
