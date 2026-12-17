# Data preparation

The code expects a JSON list at `data/train_manifest.json`. Paths may be absolute or relative to the repository root.

Each sample contains:

- `tmc_dataset_path`: directory containing `cone/cone_encoded.tmdat` and `rod/rod_encoded.tmdat`;
- keys `0`, `1`, and `2`: metadata for the corresponding COP packet;
- `cop_spatial_gt_path`: first RGB frame of the 25-frame supervision sequence;
- sparse AOP annotations containing `depth_gt_path` entries.

[`manifest.example.json`](manifest.example.json) shows one annotation for one anchor. The release training and
evaluation scripts both use COP 0. Standalone evaluation requires six valid depth
frames per 25-frame clip and stops if a clip is incomplete or a scored prediction
contains non-finite values.

For the packaged dataset, point `data.data_json` at the full
`metadata/manifest.json` in the extracted dataset. The loader resolves paths
relative to the parent of `metadata/`. Both scripts split the manifest, so
passing `val.json` would evaluate only a subset of the validation set.

The final experiment uses a deterministic per-scene 80/20 split with seed 42, implemented in `src/data_loaders/split.py`.
