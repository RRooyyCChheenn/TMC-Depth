# Checkpoints

The required weights are included in this working copy and should be tracked with Git LFS.

Place the following files in this directory:

| Filename | Purpose |
| --- | --- |
| `mm26_depth_vits.pth` | Final Stage-5 epoch-79 model used for evaluation and inference |
| `video_depth_anything_vits.pth` | Video-Depth-Anything ViT-S initialization required when constructing the model |
| `pretrained_init.pth` | Epoch-79 selected checkpoint from `configs/train_feature_alignment.yaml`; initializes release training |

## Integrity

| Filename | Size (bytes) | SHA256 |
| --- | ---: | --- |
| `mm26_depth_vits.pth` | 253054299 | `816d5d2eff5daa363f16072d5a560ec6afa9dc7500451180a0ed880ee5306b0d` |
| `video_depth_anything_vits.pth` | 116440756 | `13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609` |
| `pretrained_init.pth` | 136609959 | `4b333472ed9799cf5b73bfe8f869e7cee7b8df4853fc11cf3ec7da277bf22588` |

The final public model must be exported from:

```text
model_best_full_stage5_joint_finetune_real_anchor_ori_res.pth
epoch: 79
SHA256: 6c66bc0a9507a5a08a9dff8309a5a76f64b0d3d22a6a17a56541c15f876d111b
```

The checked-in checkpoints are weights-only release artifacts. Optimizer state,
machine-specific training configuration, validation metadata, and the duplicate
frozen teacher weights are omitted. The source epoch and source SHA256 remain in
each file for provenance.

To reproduce `mm26_depth_vits.pth` from the original full training checkpoint:

```bash
python scripts/prepare_checkpoint.py \
  /path/to/model_best_full_stage5_joint_finetune_real_anchor_ori_res.pth \
  --output checkpoints/mm26_depth_vits.pth
```

The exporter verifies the original source checksum and epoch before writing the
