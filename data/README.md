# Data preparation

[Download, verify and extract TartanAir-CVS](https://huggingface.co/datasets/AlexxxChen/TartanAir-CVS#download-and-extract).
Set `data.data_json` in the training or evaluation config to the full manifest:

```yaml
data:
  data_json: "/path/to/TartanAir-CVS/metadata/manifest.json"
```

Paths inside the manifest are relative to the directory containing `metadata/`.

Both scripts split the full manifest within each scene (80/20, seed 42):
9,015 training clips and 2,244 test clips. The packaged `val.json` lists
those same test clips. Passing it instead would split them a second time.

For a custom dataset, the default manifest is `data/train_manifest.json`.
Use a JSON list with absolute paths or paths relative to the repository root.

Each sample contains:

- `tmc_dataset_path`: directory containing `cone/cone_encoded.tmdat` and `rod/rod_encoded.tmdat`;
- keys `0`, `1`, and `2`: metadata for the corresponding COP packet;
- `cop_spatial_gt_path`: first RGB frame of the 25-frame supervision sequence;
- sparse AOP annotations containing `depth_gt_path` entries.

[`manifest.example.json`](manifest.example.json) shows one annotation for one anchor.
Pose files are not required.

## Evaluation protocol

Training and evaluation use COP 0 and six labeled depth frames per 25-frame clip.
The same 20% test split is used for validation, checkpoint selection and final evaluation.

For each stage, training saves the first validation checkpoint as the stage best.
A later checkpoint replaces it if at least three of the six clip-aligned depth
metrics match or improve on the previous best. The depth training config
validates at epochs 19, 39, 59 and 79 (zero-based).
