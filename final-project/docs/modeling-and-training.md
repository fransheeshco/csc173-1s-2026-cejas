# Model and training contract

This stage implements the two proposal-defined change-segmentation baselines while keeping the
held-out future endpoint inaccessible. It does not contain scientific results.

## Architectures

Both models consume the same ordered ten Sentinel-2 bands for an earlier and a later year and emit
one full-resolution addition logit map.

- **Siamese U-Net:** one shared ImageNet-pretrained ResNet-18 encoder is applied to both dates.
  Corresponding earlier and later features are concatenated in temporal order at all five scales,
  then decoded by a GroupNorm U-Net decoder.
- **Early-fusion U-Net:** the ordered tensors are stacked as `[earlier, later]` and passed through a
  matched ResNet-18 U-Net. The 20-channel input convolution initializes both temporal halves from
  the same ten-band mapping and divides each half by two, preserving the pretrained response when
  the two dates are identical.

For the ten-band mapping, ImageNet red, green, and blue filters initialize B4, B3, and B2. The mean
RGB filter initializes the remaining Sentinel-2 bands. This is an explicit starting assumption;
the filters remain trainable.

## Training controls

The immutable defaults are in `configs/training.json`:

- three predeclared seeds: 173, 317, and 911;
- AdamW, learning rate `3e-4`, weight decay `1e-4`;
- batch size 8 with two-step gradient accumulation;
- at most 40 epochs with patience 7 on validation loss;
- mixed precision on CUDA;
- equally weighted masked BCE and soft Dice losses;
- positive class weight computed from valid training pixels only; and
- an F1-maximizing threshold selected only from validation predictions.

The training dataset applies deterministic, synchronized flips and quarter-turn rotations to both
dates, the target, and the validity mask. The validity mask excludes invalid/no-data pixels from
losses and metrics. No cloud-quality layer exists in the prepared cache, so this does not claim to
remove every cloud-contaminated pixel.

## Leakage boundary

`run_training` constructs only train and validation datasets. `PatchDataset` raises an error if
code requests the test split without the explicit `allow_test=True` final-evaluation opt-in. A run
receipt records `test_split_accessed: false`.

The final test split must remain locked until all of the following are frozen from training and
validation evidence: architecture, optimizer settings, stopping rule, checkpoint, and decision
threshold. Test access will be implemented as a separate final-evaluation command and receipt.

## Low-storage execution

Use `notebooks/model_smoke_test.ipynb` first. It copies the 495.9 MB prepared archive from Drive to
Colab's ephemeral disk, verifies SHA-256, extracts it under `/content`, runs model-specific tests,
and executes one training and validation batch per architecture. It writes only a small smoke
receipt to Drive; one-batch checkpoints stay ephemeral.

After the smoke gate passes, full runs should follow one model and one seed at a time. Keep the
prepared archive and durable run receipts/checkpoints in Drive, but copy the prepared cache to
`/content` before each run to avoid slow per-patch Drive reads. Delete the ephemeral extraction
when the Colab runtime is no longer needed.

`notebooks/model_training.ipynb` enforces that pattern and refuses full training without a GPU.
After every completed epoch it atomically replaces `latest-training-state.pt`, which contains the
model, optimizer, mixed-precision scaler, random-number states, history, and early-stopping state.
The best validation model is stored separately as `best-validation-loss.pt`. If Colab disconnects,
run the same notebook with the same model and seed; it resumes at the next unfinished epoch.
