# Dataset acquisition and Björkdal identity gate

This stage prepared the project to receive EuroMineNet without downloading it to the local device.
The full 18.4 GB archive was handled in ephemeral Colab storage. Only the verified Björkdal site
package and provenance receipts are retained in Google Drive.

## Verified checkpoint

The completed acquisition checkpoint is:

- site identity: `Sweden_7` (unique raster containing the cited Björkdal point, about 0.57 km from
  raster centroid, followed by visual RGB/mask confirmation);
- raw site package: `bjorkdal-sweden_7-2015-2024.tar`, 39,464,960 bytes;
- SHA-256: `8e9672b13403c4a5d1144f4c0fabe628b6e2e222e93c565b1f040144a5cea846`;
- durable location: `EuroMineNet-Bjorkdal/acquisition-v1/raw-site/` in Google Drive;
- evidence: manifest, acquisition receipt, archive receipt/inventory, quicklook, candidate report,
  and identity report in the adjacent Drive receipts folder.

Do not repeat the full-dataset download for preprocessing. Use the site-only package through the
Colab notebook in `notebooks/bjorkdal_preprocessing.ipynb`.

## Before downloading

1. Use the repository's Python 3.11 environment for local development. The preprocessing notebook
   has also been executed successfully with Colab's Python 3.13 runtime; validate the separate
   PyTorch training stack in Colab before beginning model experiments.
2. Keep enough local capacity for the 18.4 GB archive, extracted data, and temporary extraction
   overhead. The readiness command uses a conservative minimum of three times the archive size.
   Do not place source imagery inside Git.
3. Generate a readiness record:

   ```bash
   .venv/bin/eurominenet-pilot environment \
     --storage-path /path/to/local/data \
     --output final-project/artifacts/readiness/environment.json
   ```

The command is read-only. It records the runtime, installed packages, and free space. A missing
training dependency is expected before the training extra is installed.

## Verify an existing archive

After a separately approved download, verify the publisher's byte size, MD5, and ZIP signature:

```bash
.venv/bin/eurominenet-pilot archive verify /path/to/EuroMineNet.zip \
  --output final-project/artifacts/readiness/archive-receipt.json
```

A nonzero exit status means the archive is not approved for extraction. Preserve the receipt with
the experiment records. Do not modify the source archive after it passes.

Inspect the archive's central directory without extracting file payloads:

```bash
.venv/bin/eurominenet-pilot archive inventory /path/to/EuroMineNet.zip \
  --output final-project/artifacts/readiness/archive-inventory.json
```

Review `swedish_site_directories` and the completeness flag for every site. Central-directory
inspection does not prove the content of each GeoTIFF; raster validation occurs after extraction.

## Identify Björkdal without guessing

The public EuroMineNet code uses anonymous folders such as `Sweden_1` and does not map them to mine
names. The project configuration records the WGS84 position from the mine operator's *NI 43-101
Technical Report on the Björkdal Gold Mine* (31 March 2023, section 1.3.1): 20°35′26″ E,
64°56′7″ N. The decimal conversion and source URL live in `configs/bjorkdal.json`.

After extracting the Swedish candidate folders, rank them spatially:

```bash
.venv/bin/eurominenet-pilot locate-site /path/to/extracted/EuroMineNet \
  --output final-project/artifacts/readiness/bjorkdal-candidates.json
```

To test another cited point, override all three of `--latitude`, `--longitude`, and
`--coordinate-source` together. Partial overrides fail instead of mixing evidence sources.

The tool transforms each 2015 raster boundary to WGS84, reports whether it contains the reference
point, and ranks candidates by centroid distance. It intentionally does not modify
`configs/bjorkdal.json`.

The identity review completed these checks before setting `site_directory`:

- open the unique spatial candidate in QGIS;
- compare the RGB image and footprint mask with a reliable Björkdal map or boundary;
- confirm the raster covers the mine rather than a nearby Swedish site;
- save a short identity note with the coordinate citation, candidate report, and screenshots; and
- have the identity note reviewed before preprocessing begins.

If the dataset is replaced or its rasters are regenerated, repeat this identity gate rather than
assuming the anonymous folder mapping remains stable.

## Cloud and invalid-data boundary

This stage does not recreate Sentinel-2 composites in Google Earth Engine. If the extracted archive
contains a documented cloud-quality layer, add and test its declared rule before preparation. If it
does not, filter only Rasterio validity masks, NoData, and non-finite pixels and report the lack of
automated cloud filtering as a limitation.

The verified Björkdal package has no separate cloud-quality layer. The pilot therefore applies only
the invalid-data rule above and records the absence of automated cloud filtering as a limitation.
Its labels also lack CRS and geotransform metadata; the pipeline requires pixel-dimension alignment
for those labels and rejects conflicting explicit spatial metadata.
