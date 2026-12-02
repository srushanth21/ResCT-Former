# ResCT-Former: An Efficient Hybrid Siamese Transformer for Urban Building Change Detection

[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.6-76B900.svg?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![JURSE 2027](https://img.shields.io/badge/JURSE-2027%20Submission-005571.svg)](https://github.com/srushanth21/ResCT-Former)

Official PyTorch implementation of **ResCT-Former** (*Srushanth Reddy, Bulla Rajesh — IIIT Sri City*), a hybrid Siamese Transformer for very-high-resolution (VHR) urban building change detection. ResCT-Former pairs an ImageNet-1K pretrained Siamese **ResNet-34** encoder (`0.1×` differential LR) with **Bidirectional Cross-Temporal Attention (CTA)** strictly at deep semantic stages (`C3`, `C4`), per-stage order-invariant **Change Enhancement Feature Fusion (CEFF)**, and a progressive U-Net decoder with **cascaded 2× PixelShuffle** upsampling and auxiliary deep supervision.

---

## Architecture

![ResCT-Former Architecture](assets/architecture.png)

* **Encoder:** ImageNet-1K pretrained Siamese ResNet-34 (`C1`–`C4`, channels `[64, 128, 256, 512]`) trained with `0.1×` differential learning rate.
* **Bidirectional CTA (`C3` & `C4`):** 8-head cross-temporal attention with spatial reduction `r = 2` and `DWConv3×3` positional bias; `C1` and `C2` bypass attention to preserve fine spatial edges.
* **CEFF:** Per-stage order-invariant fusion `Dropout(ReLU(BN(Conv3×3(|F_pre - F_post|))))` (`p = 0.1`).
* **Decoder & Deep Supervision:** Top-down `1×1` projections to `256` channels, `2×` bilinear FPN fusion, two cascaded `2×` `PixelShuffle` stages, and auxiliary `1×1` heads at `f3` (`0.4`) and `f2` (`0.2`) trained with 200-epoch Binary Cross-Entropy (BCE).

---

## Key Highlights

* **Accuracy–Efficiency Pareto Frontier:** Achieves **84.55% IoU / 91.63% F1** on LEVIR-CD using **31.00M** parameters and **37.03 GFLOPs** (`2× MACs` via `thop` at `256×256`), reducing FLOPs by **72.0%** vs. ScratchFormer (`132.40 GFLOPs`) and **30.3%** vs. RWKV-CD (`53.12 GFLOPs`).
* **Selective Deep Cross-Temporal Reasoning:** Restricting Bidirectional CTA to `C3` and `C4` with `r = 2` spatial reduction models global temporal correspondence without quadratic attention overhead at high resolutions.
* **Standard-Operator Deployment:** Built exclusively from standard 2D convolutions, dot-product attention, and `PixelShuffle`—no custom CUDA kernels—running at **68.7 FPS** (`14.55 ms`, `187.95 MB` VRAM) in FP32 and **112.1 FPS** (`8.92 ms`, `124.50 MB` VRAM) in FP16 on an RTX 3050 Laptop GPU (`batch_size=1`).
* **Cross-Dataset Generalization:** Transfers cleanly to **WHU-CD**, reaching **88.25% IoU / 93.76% F1 / 99.50% OA** under the same 200-epoch deeply supervised BCE recipe.

---

## Benchmark Results

### Quantitative Comparison on LEVIR-CD & WHU-CD (`256×256`, Single-Pass)

| Model | Params (M) | FLOPs (G) | LEVIR IoU (%) | LEVIR F1 (%) | LEVIR OA (%) | WHU IoU (%) | WHU F1 (%) | WHU OA (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BIT | 3.50 | 12.00 | 80.68 | 89.31 | 98.92 | 83.14 | 90.80 | -- |
| DMINet | 6.24 | 14.42 | 82.99 | 90.71 | 99.07 | 79.68 | 88.69 | 98.97 |
| ChangeFormer | 41.00 | 202.80 | 82.48 | 90.40 | 99.04 | 82.88 | 90.64 | -- |
| SwinSUNet | 29.10 | 42.50 | 83.54 | 91.03 | 99.08 | 79.85 | 88.80 | 98.88 |
| TransUNetCD | 38.40 | 68.20 | 83.67 | 91.11 | 99.10 | 83.43 | 90.96 | -- |
| ScratchFormer | 36.95 | 132.40 | **84.63** | **91.68** | **99.16** | 85.46 | 92.16 | 99.40 |
| RWKV-CD | 20.85 | 53.12 | 84.48 | 91.59 | -- | 85.97 | 92.46 | -- |
| **ResCT-Former (Ours)** | **31.00** | **37.03** | **84.55** | **91.63** | **99.16** | **88.25** | **93.76** | **99.50** |

*On LEVIR-CD, ResCT-Former attains Precision = `92.84%`, Recall = `90.45%`, and MCC = `0.9119`.*

### Ablation Study on LEVIR-CD (200-Epoch Deeply Supervised BCE, Seed 1010)

| Mode | Configuration | Test IoU (%) | $\Delta$ IoU | Test F1 (%) |
| :--- | :--- | :---: | :---: | :---: |
| `E0` | **Full ResCT-Former** | **84.55** | -- | **91.63** |
| `A1` | w/o CTA (`C3` & `C4`) | 83.96 | -0.59 | 91.28 |
| `A2` | w/o PixelShuffle (`4×` Bilinear) | 84.10 | -0.45 | 91.37 |
| `A3` | w/o Deep Supervision (`f2`, `f3`) | 83.94 | -0.61 | 91.27 |
| `A4` | w/o CEFF (Raw `\|F_pre - F_post\|`) | 83.56 | -0.99 | 91.04 |

---

## Repository Structure

```text
ResCT-Former/
├── assets/                     # Architecture & qualitative result figures
├── config.py                   # Default hyperparameters & dataset_root
├── train.py                    # Training loop (AdamW, cosine LR, AMP, grad accum, resume)
├── test.py                     # Single-pass test evaluation & visual overlay export
├── prepare_levir.py            # Official LEVIR-CD (1024x1024) -> 256x256 tiler
├── prepare_whu.py              # Official WHU-CD -> 256x256 (6,096 / 762 / 762) preprocessor
├── prepare_dsifn.py            # DSIFN-CD -> LEVIR-CD layout helper
├── inference.ipynb             # Interactive single-pair inference notebook
├── requirements.txt            # Core Python dependencies
├── dataset/
│   ├── levir_loader.py         # PyTorch Dataset (train/val/test A, B, label)
│   └── transforms.py           # Synchronized bi-temporal augmentations
├── models/
│   ├── model.py                # AdaptiveScratchFormerCD (ResCT-Former)
│   ├── backbone.py             # ImageNet-1K Siamese ResNet-34
│   ├── cross_temporal_attn.py  # Bidirectional Cross-Temporal Attention (CTA)
│   ├── ceff.py                 # Change Enhancement Feature Fusion (CEFF)
│   └── decoder.py              # Progressive U-Net + cascaded 2x PixelShuffle decoder
├── utils/
│   ├── losses.py               # BCEDiceLoss (configurable BCE/Dice/Focal/Lovász weights)
│   ├── metrics.py              # IoU, F1, OA MetricTracker
│   └── train_utils.py          # Dataloaders, checkpoint I/O, change overlay saver
└── Paper/
    ├── evaluate_all.py         # Full metrics + thop FLOPs/Params + FPS/VRAM profiler
    └── ...                     # LaTeX sources and figure scripts
```

---

## Installation & Environment Setup

Tested with Python 3.9+, PyTorch 2.6, and CUDA 12.6:

```bash
conda create -n resctformer python=3.9 -y
conda activate resctformer

# Install PyTorch matching your CUDA toolkit (example: CUDA 12.6)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# Install remaining dependencies
pip install -r requirements.txt
pip install thop  # Optional: required only for Paper/evaluate_all.py FLOPs profiling
```

---

## Dataset Preparation

[`dataset/levir_loader.py`](dataset/levir_loader.py) expects `train/`, `val/`, and `test/` splits with `A/`, `B/`, and `label/` subdirectories (supporting `.png`, `.jpg`, `.tif`):

```text
<dataset_root>/
├── train/  (A/, B/, label/)
├── val/    (A/, B/, label/)
└── test/   (A/, B/, label/)
```

* **LEVIR-CD (256×256):** Download the 3 official zip files (`train.zip`, `val.zip`, `test.zip`) from [LEVIR-CD](https://justchenhao.github.io/LEVIR/), extract them into `train/`, `val/`, and `test/` inside one folder, and run:
  ```bash
  python prepare_levir.py --src_dir "<path_to>/LEVIR CD" --dest_dir "<path_to>/LEVIR-CD256"
  ```
  This generates `7,120` train / `1,024` val / `2,048` test non-overlapping `256×256` patches.
* **WHU-CD (256×256):** Download **`Building change detection dataset add.zip`** from the official [WHU Building Change Detection Dataset](http://gpcv.whu.edu.cn/data/building_dataset.html), extract it (contains `1. The two-period image data` with the cleaned `change_label` masks), and run:
  ```bash
  python prepare_whu.py --src_dir "<path_to>/WHU CD/1. The two-period image data" --dest_dir "<path_to>/WHU-CD256" --split_mode community --seed 42
  ```
  This generates `6,096` train / `762` val / `762` test non-overlapping `256×256` patches.

---

## Training, Evaluation & Inference

**Pretrained Weights:** Coming soon / upon acceptance.

### 1. Training (200-Epoch Deeply Supervised BCE)
Default settings in `train.py`: AdamW (`--lr 3e-4`, backbone at `0.1×`), cosine schedule with `--warmup_epochs 5`, `--amp` enabled, `--batch_size 8 --accum_steps 2` (effective batch size `16`).

```bash
# LEVIR-CD (Seed 1010)
python train.py --exp_mode E0 --seed 1010 --epochs 200 \
  --bce_weight 1.0 --dice_weight 0 --focal_weight 0 --lovasz_weight 0 \
  --dataset_root "<path_to>/LEVIR-CD256" --output_dir outputs/CE_only

# WHU-CD (Seed 1010)
python train.py --exp_mode E0 --seed 1010 --epochs 200 \
  --bce_weight 1.0 --dice_weight 0 --focal_weight 0 --lovasz_weight 0 \
  --dataset_root "<path_to>/WHU-CD256" --output_dir outputs/WHU_CE_only_community
```

* **Ablations (`A1`–`A4`):** Replace `--exp_mode E0` with `A1` (w/o CTA), `A2` (w/o PixelShuffle), `A3` (w/o Deep Supervision), or `A4` (w/o CEFF).
* **6 GB VRAM GPUs:** Use `--batch_size 4 --accum_steps 4` (identical effective batch size `16`). Resume interrupted runs with `--resume <output_dir>/last_seed1010.ckpt`.

### 2. Evaluation & Profiling
```bash
# Single-pass test evaluation + visual overlays
python test.py --checkpoint outputs/CE_only/best_seed1010.ckpt --exp_mode E0 \
  --dataset_root "<path_to>/LEVIR-CD256" --save_vis_dir outputs/CE_only/vis

python test.py --checkpoint outputs/WHU_CE_only_community/best_seed1010.ckpt --exp_mode E0 \
  --dataset_root "<path_to>/WHU-CD256" --save_vis_dir outputs/WHU_CE_only_community/vis

# Optional: full metrics + thop Params/FLOPs + FP32/FP16 FPS/VRAM profiling
python Paper/evaluate_all.py
```

### 3. Single-Pair Inference
Open [`inference.ipynb`](inference.ipynb), set `DATASET` (`"LEVIR"` or `"WHU"`), `SPLIT`, `EXP_MODE="E0"`, `CKPT_PATH`, and `IMAGE_NAME`, and run all cells to save `predicted_map.png`.

---

## Qualitative Results

![Qualitative Error Map Comparison on LEVIR-CD](assets/qualitative_error_maps.png)

*Color-coded LEVIR-CD error maps comparing ResCT-Former predictions against ground truth (Green: TP, Red: FP, Blue: FN, White: TN).*

---

## License
This project is released under the MIT License.
