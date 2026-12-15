# CoBAL: Confidence-Gated Consistency and Class-Balanced Active Learning for Long-Tail Semantic Segmentation

![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)

![PyTorch 2.14](https://img.shields.io/badge/PyTorch-2.14-ee4c2c.svg)

![CUDA 13.0](https://img.shields.io/badge/CUDA-13.0-76b900.svg)

![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Official PyTorch implementation of **"CoBAL: A confidence-gated consistency and class-balanced active learning framework for long-tail semantic segmentation"** *(submitted to Computers and Electrical Engineering)*.

---

## Overview

Dense pixel-level annotation for semantic segmentation is costly and severely affected by long-tail class imbalance. **CoBAL** is a backbone-agnostic, deployment-free active learning framework that couples two complementary stages within each active learning cycle—introducing **zero extra parameters and zero inference latency** at deployment:

- **Stage 1 — Confidence-Gated Multi-Scale Consistency Training (Mod 1 & Mod 2):** Combines supervised cross-entropy on the labeled pool with orientation-preserving multi-scale unlabeled consistency ($0.75\times$ and $1.25\times$ rescaling with strong photometric perturbations, strictly omitting vertical flips and transpositions), guarded by temperature sharpening ($T=0.5$), pixel-wise confidence gating ($\tau=0.70$), and linear ramp-up ($E_{\mathrm{ramp}}=3$).
- **Stage 2 — Class-Balanced Multi-View Querying & Two-Stage Diversity (Mod 3 & Mod 4):** Evaluates unlabeled scenes across $M=4$ orientation-preserving views (original, horizontal flip, $0.75\times$, $1.25\times$) via generalized pixel-wise Jensen–Shannon divergence (JSD), modulates uncertainty with online soft inverse-frequency rare-class weights ($\gamma=0.35, \epsilon=10^{-4}$) estimated strictly from the current labeled pool (zero label leakage), and selects the final batch via top-$K_c$ pre-filtering ($\alpha=2.0$) and greedy $k$-center selection in the $L_2$-normalized encoder GAP feature space.

---

## Repository Structure

```text
CoBAL/
├── datasets.py          # Cityscapes & PASCAL VOC 2012 Aug datasets, splits, and weak/strong augmentations
├── models.py            # Backbone-agnostic segmentation wrappers (SegFormer-B2 & DeepLabV3+ ResNet-50)
├── methods.py           # Active learning policies (CoBAL, Random, Entropy, QBC/MC-Dropout, Core-set) & Stage 1/2 losses
├── metrics.py           # Confusion-matrix mIoU, per-class IoU, Tail-11, Small-6, and Hard-7 evaluators
├── train_al.py          # End-to-end active learning training, querying, and validation entry point
├── requirements.txt     # Python dependencies
├── .gitignore
└── LICENSE
```

---

## Environment Setup
Experiments were conducted on Ubuntu 22.04 with NVIDIA L20 GPUs (48 GB), Python 3.10.22, PyTorch 2.14.1, TorchVision 0.29.2, CUDA 13.0, and `bfloat16` automatic mixed precision.
```bash
conda create -n cobal python=3.10 -y
conda activate cobal

# Install PyTorch 2.14.1 and matching TorchVision (select the CUDA wheel matching your driver/toolkit)
pip install torch==2.14.1 torchvision --index-url [https://download.pytorch.org/whl/cu130](https://download.pytorch.org/whl/cu130)

# Install remaining dependencies
pip install -r requirements.txt

# Validate the environment
python -c "import torch, torchvision; print('torch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"
```

---

## Dataset Preparation

### 1. Cityscapes

Download `leftImg8bit_trainvaltest.zip` and `gtFine_trainvaltest.zip` from the [Cityscapes official website](https://www.cityscapes-dataset.com/) and organize as:

```text
data/cityscapes/
├── leftImg8bit/
│   ├── train/
│   └── val/
└── gtFine/
    ├── train/
    └── val/
```

### 2. PASCAL VOC 2012 Aug

Download [PASCAL VOC 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/) and the augmented [SBD annotations](http://home.bharathh.info/pubs/codes/SBD/download.html) (10,582 training images and 1,449 validation images) and organize as:

```text
data/VOCdevkit/VOC2012/
├── JPEGImages/
├── SegmentationClass/
├── SegmentationClassAug/
└── ImageSets/
    └── Segmentation/
        ├── trainaug.txt
        └── val.txt
```

---

## Running Experiments

All benchmarks share the same fixed default CoBAL hyperparameters without dataset-specific retuning:

| Parameter           | Description                                   | Default |
|:------------------- |:--------------------------------------------- |:-------:|
| $\lambda$           | Target consistency loss weight                | `1.0`   |
| $E_{\mathrm{ramp}}$ | Linear consistency ramp-up epochs             | `3`     |
| $T$                 | Weak-view sharpening temperature              | `0.5`   |
| $\tau$              | Confidence gating threshold                   | `0.70`  |
| $\gamma$            | Rare-class inverse-frequency exponent         | `0.35`  |
| $\epsilon$          | Numerical smoothing constant                  | `1e-4`  |
| $\alpha$            | Two-stage candidate shortlist expansion ratio | `2.0`   |

> **Note:** Please verify that the CLI flag names below match the `argparse` definitions in your `train_al.py`.

### Cityscapes (10% → 40%, +5% per cycle, 35 epochs/cycle)

```bash
# SegFormer-B2 (base lr 6e-5, wd 1e-2, batch size 8; repeat for seeds 42, 100, 2026)
python train_al.py \
    --dataset cityscapes \
    --data_root /path/to/cityscapes \
    --model segformer_b2 \
    --method cobal \
    --init_ratio 0.10 --query_ratio 0.05 --rounds 6 \
    --epochs 35 --batch_size 8 --lr 6e-5 --weight_decay 1e-2 \
    --seed 42

# DeepLabV3+ (ResNet-50, base lr 1e-4, wd 1e-4, batch size 16)
python train_al.py \
    --dataset cityscapes \
    --data_root /path/to/cityscapes \
    --model deeplabv3plus \
    --method cobal \
    --init_ratio 0.10 --query_ratio 0.05 --rounds 6 \
    --epochs 35 --batch_size 16 --lr 1e-4 --weight_decay 1e-4 \
    --seed 42
```

### PASCAL VOC 2012 Aug (5% → 30%, +5% per cycle, 30 epochs/cycle)

```bash
# SegFormer-B2
python train_al.py \
    --dataset voc \
    --data_root /path/to/VOCdevkit/VOC2012 \
    --model segformer_b2 \
    --method cobal \
    --init_ratio 0.05 --query_ratio 0.05 --rounds 5 \
    --epochs 30 --batch_size 16 --lr 6e-5 --weight_decay 1e-2 \
    --seed 42

# DeepLabV3+ (ResNet-50)
python train_al.py \
    --dataset voc \
    --data_root /path/to/VOCdevkit/VOC2012 \
    --model deeplabv3plus \
    --method cobal \
    --init_ratio 0.05 --query_ratio 0.05 --rounds 5 \
    --epochs 30 --batch_size 16 --lr 1e-4 --weight_decay 1e-4 \
    --seed 42
```

Baselines (`random`, `qbc`, `entropy`, `coreset`) and the 100% fully supervised reference (`full`) can be run by switching `--method`.

---

## Main Results

### Cityscapes (40% Labeled Data)

| Backbone                     | Method                  | 40% mIoU (%)     | Avg. (10–40%)    | Recovery of Full | Tail-11 (40%)    |
|:---------------------------- |:----------------------- |:----------------:|:----------------:|:----------------:|:----------------:|
| **SegFormer-B2** *(3-seed)*  | Random                  | 72.68 ± 0.61     | 69.12 ± 0.36     | 94.79%           | 63.37 ± 0.86     |
|                              | QBC (MC-Dropout)        | 71.74 ± 0.51     | 68.78 ± 0.22     | 93.56%           | 61.88 ± 0.73     |
|                              | Entropy                 | 72.65 ± 0.13     | 69.91 ± 0.22     | 94.74%           | 63.34 ± 0.15     |
|                              | Core-set                | 73.09 ± 0.39     | 70.17 ± 0.07     | 95.31%           | 63.81 ± 0.57     |
|                              | **CoBAL (Ours)**        | **74.08 ± 0.10** | **71.18 ± 0.02** | **96.60%**       | **65.51 ± 0.15** |
|                              | *Full (100%)*           | *76.68*          | —                | *100.00%*        | *68.88*          |
| **DeepLabV3+** *(ResNet-50)* | Best Baseline (Entropy) | 67.56            | 63.81            | 93.08%           | 55.97            |
|                              | **CoBAL (Ours)**        | **69.18**        | **64.68**        | **95.32%**       | **58.46**        |
|                              | *Full (100%)*           | *72.58*          | —                | *100.00%*        | *62.92*          |

### PASCAL VOC 2012 Aug (30% Labeled Data)

| Backbone                     | Method                  | 30% mIoU (%) | Avg. (5–30%) | Recovery of Full | Small-6 (30%) | Hard-7 (30%) |
|:---------------------------- |:----------------------- |:------------:|:------------:|:----------------:|:-------------:|:------------:|
| **SegFormer-B2**             | Best Baseline (Random)  | 79.04        | 77.01        | 97.21%           | 64.09         | 56.69        |
|                              | **CoBAL (Ours)**        | **80.05**    | **77.94**    | **98.45%**       | **64.60**     | **58.06**    |
|                              | *Full (100%)*           | *81.31*      | —            | *100.00%*        | *67.04*       | *60.62*      |
| **DeepLabV3+** *(ResNet-50)* | Best Baseline (Entropy) | 71.94        | 67.04        | 94.00%           | 56.58         | 50.91        |
|                              | **CoBAL (Ours)**        | **73.87**    | **69.56**    | **96.52%**       | **59.03**     | **52.53%**   |
|                              | *Full (100%)*           | *76.53*      | —            | *100.00%*        | *60.36*       | *55.60%*     |

### Qualitative segmentation analysis
<img width="1636" height="1074" alt="fig6" src="https://github.com/user-attachments/assets/5fceec3c-56fc-4bae-856b-25a1d64f1c73" />




