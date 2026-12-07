# Model smoke checkpoint

Run date: 2026-12-08 (Asia/Manila)

The proposal-defined model stack passed its first end-to-end Colab smoke gate. This was a wiring
and reproducibility check, not a scientific training run; its one-batch losses and thresholds must
not be reported as pilot results.

## Provenance

- Source commit: `1d38e94bbb64a54946907f753774f81280c8316a`
- Prepared cache SHA-256:
  `5bbe2175b8d4c6ade49418bdb9b2ce545369d67d35c469d140f76c752b5946cb`
- Smoke seed: `173`
- Drive receipt:
  `EuroMineNet-Bjorkdal/acquisition-v1/runs/model-smoke-1d38e94.json`
- Execution storage: prepared cache copied from Drive to ephemeral Colab `/content`

## Gates passed

- The prepared archive checksum matched before extraction.
- All eight PyTorch-specific tests passed, covering model output shape, shared Siamese weights,
  symmetric early-fusion initialization, synchronized augmentation, the test lock, masked loss,
  masked metrics, and validation threshold selection.
- Early fusion completed one train batch and one validation batch with 19,187,489 trainable
  parameters.
- Siamese completed one train batch and one validation batch with 22,326,433 trainable parameters.
- Both run results recorded `smoke_run: true` and `test_split_accessed: false`.
- The one-batch checkpoints remained ephemeral; only the small JSON receipt was retained in Drive.

## Next experiment boundary

Full training should use a GPU runtime and run one model/seed combination at a time. The committed
`configs/training.json` remains the experiment contract. Training may use only the train and
validation splits; the test split stays locked until every model checkpoint and validation-derived
threshold is frozen.
