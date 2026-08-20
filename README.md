<div align="center">

# Beyond Sensing Fragility

### Complementary-Pathway Distillation for Robust Depth Estimation

**ACM Multimedia 2026**

Xiangru Chen · Yapeng Meng · Yuguo Chen · Lijian Wang  
Taoyi Wang · Zheyu Yang · Yihan Lin · Rong Zhao

[![Paper](https://img.shields.io/badge/Paper-ACM%20Digital%20Library-0085CA?style=flat-square)](https://doi.org/10.1145/3767308.3835920)
[![Conference](https://img.shields.io/badge/ACM%20MM-2026-6A5ACD?style=flat-square)](https://doi.org/10.1145/3767308.3835920)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](#installation)
[![License](https://img.shields.io/badge/License-GPL--3.0--only-blue?style=flat-square)](LICENSE)

[**Paper**](https://doi.org/10.1145/3767308.3835920) ·
[**Video**](assets/demo_grid.mp4) ·
[**Models**](checkpoints/README.md) ·
[**Data format**](data/README.md)

<img src="assets/demo_grid.gif" width="100%" alt="Qualitative depth results under severe imaging degradation">

<sub>Each scene shows, from left to right: degraded COP image, high-speed spatial-difference signal, and predicted depth. Click <a href="assets/demo_grid.mp4">here</a> for the MP4 version.</sub>

</div>

## Overview

RGB depth foundation models are powerful, but their predictions become fragile
when motion blur, under-exposure, or over-exposure corrupts the input image. We
approach this problem at the sensing level with a Complementary Vision Sensor
(CVS), which physically separates visual information into:

- a low-rate **cognition-oriented pathway (COP)** carrying stable semantic context;
- a high-rate **action-oriented pathway (AOP)** carrying sharp spatial-difference
  signals for geometry.

Our complementary-pathway distillation framework transfers priors from a frozen
Video Depth Anything teacher into this dual-pathway representation. A structural
ViT learns from the two-channel spatial-difference signal, while asymmetric
cross-attention injects semantic context from the COP branch. Progressive
distillation first establishes clean cross-modal alignment and then adapts the
model to real degraded observations.

```text
degraded COP frame ──> semantic ViT ───────────────┐
                                                   │ key / value
high-speed SD sequence ──> structural ViT ──> cross-attention ──> temporal DPT ──> depth sequence
                                                   │ query
Video Depth Anything teacher ──> feature/depth supervision during training
```

### Highlights

- **Robust sensing-aware depth:** combines degraded RGB semantics with
  degradation-resistant spatial-difference geometry.
- **Progressive asymmetric distillation:** bridges modality, temporal, and
  photometric gaps without training a depth foundation model from scratch.
- **Temporally dense prediction:** consumes 25-frame CVS sequences and supports
  the sensor's 757-FPS equivalent temporal resolution.
- **Reproducible release:** includes the final checkpoint, its initialization
  checkpoint, exact configs, checksums, and evaluation scripts.

## Installation

The reference environment uses Python 3.10, PyTorch 2.1.1, CUDA, and Linux.

```bash
conda create -n cvs_depth python=3.10 -y
conda activate cvs_depth
pip install --upgrade pip
pip install -r requirements.txt
```

`xformers` is optional. When unavailable, the included DINOv2 implementation
falls back to standard PyTorch attention.

## Pretrained models

The release uses three checkpoints, stored in `checkpoints/` through Git LFS:

| Checkpoint | Role |
| --- | --- |
| `mm26_depth_vits.pth` | Final ViT-S model used for the reported evaluation |
| `video_depth_anything_vits.pth` | Frozen Video Depth Anything teacher initialization |
| `pretrained_init.pth` | Selected feature-alignment model used to initialize release training |

After cloning, fetch the binary weights with:

```bash
git lfs install
git lfs pull
```

Exact file sizes, SHA256 checksums, and the inference-only exporter are listed
in [checkpoints/README.md](checkpoints/README.md).

## Data preparation

The dataset itself is not included. Prepare the Tianmou/TartanAir-CVS data and
save a manifest at:

```text
data/train_manifest.json
```

The manifest schema, Tianmou packet layout, depth-label fields, and path rules
are documented in [data/README.md](data/README.md). A minimal example is
available at [data/manifest.example.json](data/manifest.example.json).

The release uses a deterministic per-scene 80/20 train/test split with seed 42.

## Evaluation

With the dataset manifest and checkpoints in place, run:

```bash
bash scripts/evaluate.sh
```

Useful overrides include:

```bash
GPU=1 BATCH_SIZE=4 NUM_WORKERS=8 bash scripts/evaluate.sh
```

The evaluator processes the complete validation split at `320 × 640`, converts
predicted disparity to depth in `[0.1, 80]` metres, and applies least-squares
scale-and-shift alignment. It reports both per-frame and per-clip metrics.

## Training

The released model has two consecutive training parts. All epoch indices below
are zero-based.

### 1. Feature alignment

The first run aligns the structural encoder and cross-attention layers with
frozen teacher features under clear COP anchors. It uses MSE and cosine feature
losses with weights `1` and `5`, respectively, while the depth decoder remains
frozen.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
CONFIG=configs/train_feature_alignment.yaml \
bash scripts/train.sh
```

The source run contains 100 epochs (`0–99`). Its selected checkpoint was saved
at epoch 79 with validation loss `18.903796` and is included as
`checkpoints/pretrained_init.pth`.

### 2. Release depth training

The second run initializes from `pretrained_init.pth`, progressively introduces
depth supervision and real degraded COP anchors, and finishes with full-resolution
fine-tuning:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
NPROC_PER_NODE=2 \
CONFIG=configs/train_release.yaml \
bash scripts/train.sh
```

The release schedule covers epochs `0–80`, i.e. **81 epochs** in total:

| Stage | Epochs | Anchor | Optimization |
| --- | ---: | --- | --- |
| Decoder warm-up | 0–19 | Clear COP | Decoder-focused depth training |
| Joint fine-tuning | 20–29 | Clear COP | Joint model optimization |
| Real-anchor decoder warm-up | 30–44 | Degraded COP | Decoder-focused adaptation |
| Real-anchor joint fine-tuning | 45–59 | Degraded COP | Full-model adaptation |
| Original-resolution fine-tuning | 60–80 | Degraded COP | Full `320 × 640` training |

The complete checkpoint lineage is:

```text
Video Depth Anything ViT-S
  └─> feature alignment, 100 epochs (selected epoch 79)
       └─> pretrained_init.pth
            └─> release depth training, 81 epochs
                 └─> final Stage-5 model (selected epoch 79)
```

## Repository layout

```text
assets/        qualitative video and README preview
checkpoints/   released weights, checksums, and export instructions
configs/       feature-alignment and release-training configurations
data/          manifest schema and example
scripts/       training, evaluation, and checkpoint export entry points
src/           model, trainer, data loader, and evaluator
third_party/   upstream notices and preserved licenses
```

## Citation

If this work is useful for your research, please cite:

```bibtex
@inproceedings{chen2026beyond,
  author    = {Xiangru Chen and Yapeng Meng and Yuguo Chen and Lijian Wang and
               Taoyi Wang and Zheyu Yang and Yihan Lin and Rong Zhao},
  title     = {Beyond Sensing Fragility: Complementary-Pathway Distillation for
               Robust Depth Estimation},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  doi       = {10.1145/3767308.3835920}
}
```

## Acknowledgements

This repository builds on
[Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything),
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), and
[TianmouCV](https://github.com/Tianmouc/tianmoucv). Please see
[third_party/NOTICE.md](third_party/NOTICE.md) for exact upstream revisions,
local modifications, and license information.

## License

The project's original source code, configurations, documentation, and released
model contributions are licensed under the
[GNU General Public License v3.0 only](LICENSE) (`GPL-3.0-only`), unless stated
otherwise. Third-party components and embedded upstream material remain subject
to their original licenses; see [third_party/NOTICE.md](third_party/NOTICE.md).
