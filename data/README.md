# Data preparation

The code expects a JSON list at `data/train_manifest.json`. Paths may be absolute or relative to the repository root.

Each sample contains:

- `tmc_dataset_path`: directory containing `cone/cone_encoded.tmdat` and `rod/rod_encoded.tmdat`;
- keys `0`, `1`, and `2`: metadata for the corresponding COP packet;
- `cop_spatial_gt_path`: first RGB frame of the 25-frame supervision sequence;
- sparse AOP annotations containing `depth_gt_path` entries.

See `manifest.example.json` for the minimal structure. For exact paper reproduction, publish a sanitized relative-path manifest or an explicit list of sample IDs. The original local manifest is not included because it contains machine-specific absolute paths.

The final experiment uses a deterministic per-scene 80/20 split with seed 42, implemented in `src/data_loaders/split.py`.
