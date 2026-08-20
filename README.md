<div align="center">

# Beyond Sensing Fragility

### Complementary-Pathway Distillation for Robust Depth Estimation

**ACM Multimedia 2026**

<p>
  <a href="https://www.tsinghua.edu.cn/"><img src="assets/affiliations/tsinghua-university.svg" height="82" alt="Tsinghua University"></a>
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.xmu.edu.cn/"><img src="assets/affiliations/xiamen-university.svg" height="82" alt="Xiamen University"></a>
</p>

<h4>
Xiangru Chen<sup>1</sup> · Yapeng Meng<sup>1</sup> · Yuguo Chen<sup>1</sup> · Lijian Wang<sup>1</sup><br>
Taoyi Wang<sup>2</sup> · Zheyu Yang<sup>2</sup> · Yihan Lin<sup>3*</sup> · Rong Zhao<sup>1*</sup>
</h4>

<sub><sup>1</sup> Tsinghua University &nbsp; <sup>2</sup> Primevision Technology &nbsp; <sup>3</sup> Xiamen University &nbsp; <sup>*</sup> Corresponding authors</sub>

<br><br>

[![Paper](https://img.shields.io/badge/Paper-ACM%20DL-0085CA?style=flat-square)](https://doi.org/10.1145/3767308.3835920)
[![Demo](https://img.shields.io/badge/🎬-Demo-E34F26?style=flat-square)](assets/demo_grid.mp4)
[![Models](https://img.shields.io/badge/🤗-Models-FFD21E?style=flat-square)](checkpoints/README.md)
[![Data](https://img.shields.io/badge/📦-Data%20Format-2EA44F?style=flat-square)](data/README.md)
[![License](https://img.shields.io/badge/License-GPL--3.0--only-blue?style=flat-square)](LICENSE)

<a href="assets/teaser.pdf"><img src="assets/teaser.png" width="100%" alt="TMC-Depth motivation and robust complementary-pathway prediction"></a>

<sub>Conventional depth models degrade with corrupted RGB; complementary CVS pathways preserve robust, high-rate depth.</sub>

</div>

## 🚀 Overview

> **TL;DR:** TMC-Depth combines degraded COP semantics with high-speed spatial-difference geometry and distills Video Depth Anything priors for robust, temporally dense depth estimation.

- 🛡️ **Robust:** designed for motion blur, under-exposure, and over-exposure.
- ⚡ **Dense:** predicts a 25-frame depth sequence from complementary CVS pathways.
- 🎓 **Efficient:** transfers a frozen video-depth foundation model instead of training one from scratch.

<p align="center"><a href="assets/framework.pdf"><img src="assets/framework.png" width="100%" alt="TMC-Depth framework"></a><br><sub>Feature-space and output-space distillation from a frozen video-depth teacher.</sub></p>

## 📢 News

- **Aug 21, 2026:** 🚀 Code, pretrained models, and training/evaluation configs released.
- **Jul 10, 2026:** 🎉 Paper accepted to **ACM Multimedia 2026**.

## 🔧 Installation

The reference environment uses Python 3.10, PyTorch 2.1.1, CUDA, and Linux.

```bash
conda create -n cvs_depth python=3.10 -y
conda activate cvs_depth
pip install --upgrade pip
pip install -r requirements.txt
```

`xformers` is optional. When unavailable, the included DINOv2 implementation
falls back to standard PyTorch attention.

## 📦 Pretrained Models

The release uses three checkpoints, stored in `checkpoints/` through Git LFS:


| Checkpoint                      | Role                                                                 |
| ------------------------------- | -------------------------------------------------------------------- |
| `mm26_depth_vits.pth`           | Final ViT-S model used for the reported evaluation                   |
| `video_depth_anything_vits.pth` | Frozen Video Depth Anything teacher initialization                   |
| `pretrained_init.pth`           | Selected feature-alignment model used to initialize release training |


Checkpoints use Git LFS. If a clone contains pointer files instead of weights, run:

```bash
git lfs install
git lfs pull
```

Exact file sizes, SHA256 checksums, and the checkpoint exporter are listed
in [checkpoints/README.md](checkpoints/README.md).

## 🗂️ Data Preparation

The dataset itself is not included. Prepare the Tianmou/TartanAir-CVS data and
save a manifest at:

```text
data/train_manifest.json
```

The manifest schema, Tianmou packet layout, depth-label fields, and path rules
are documented in [data/README.md](data/README.md). A minimal example is
available at [data/manifest.example.json](data/manifest.example.json).

The release uses a deterministic per-scene 80/20 train/test split with seed 42.

## 📊 Evaluation

With the dataset manifest and checkpoints in place, run:

```bash
bash scripts/evaluate.sh
```

Useful overrides include:

```bash
GPU=1 BATCH_SIZE=4 NUM_WORKERS=8 bash scripts/evaluate.sh
```

Evaluation uses `320 × 640` inputs, depth range `[0.1, 80]` metres, and
least-squares scale-and-shift alignment with frame- and clip-level metrics.

## 🎞️ Qualitative Results

<p align="center"><a href="assets/demo_grid.mp4"><img src="assets/demo_grid.gif" width="100%" alt="Qualitative depth results under severe imaging degradation"></a><br><sub>Degraded COP · high-speed spatial-difference signal · predicted depth</sub></p>

## 🏋️ Training

The configs provide a two-part reference strategy. Epoch counts can be adjusted
according to validation convergence and available compute.

### 1. Feature Alignment

First align the structural encoder and cross-attention layers with frozen teacher
features under clear COP anchors:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
NPROC_PER_NODE=4 \
CONFIG=configs/train_feature_alignment.yaml \
bash scripts/train.sh
```

The selected alignment checkpoint is provided as
`checkpoints/pretrained_init.pth`, so this step can be skipped when starting from
the released initialization.

### 2. Progressive Depth Training

Then initialize from `pretrained_init.pth`, introduce depth supervision and
degraded COP anchors progressively, and finish with full-resolution fine-tuning:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
NPROC_PER_NODE=2 \
CONFIG=configs/train_release.yaml \
bash scripts/train.sh
```

Stage boundaries are flexible; preserve the progression from clear-anchor
alignment to degraded-anchor adaptation and full-resolution fine-tuning.

## 📖 Citation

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

## 🙏 Acknowledgements

Built on [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything),
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), and
[TianmouCV](https://github.com/Tianmouc/tianmoucv). See [third_party/NOTICE.md](third_party/NOTICE.md).

## ⚖️ License

Project contributions are licensed under [GPL-3.0-only](LICENSE). Third-party
components retain their original licenses; see [third_party/NOTICE.md](third_party/NOTICE.md).
