# ResCT-Former — Training & Command Reference Guide

This guide covers dataset preprocessing, training the primary 200-epoch deeply supervised BCE model on **LEVIR-CD** and **WHU-CD**, resuming interrupted runs, running **A1–A4** ablations, and evaluating checkpoints.

---

## 1. Automatic Epoch Logging & Checkpoints

`train.py` automatically writes clean epoch-only logs (no `tqdm` progress bars) and seed-tagged checkpoints inside `--output_dir`:
- **Log file:** `<output_dir>/train<exp_mode>_<n>.log` (auto-incremented, e.g. `trainE0_1.log`)
- **Checkpoints:** `<output_dir>/best_seed<seed>.ckpt` and `<output_dir>/last_seed<seed>.ckpt`

Example log lines:
```text
epoch=195 lr=0.000001 train(loss=0.0280, iou=0.8815, f1=0.9370, oa=0.9943) val(loss=0.0200, iou=0.8535, f1=0.9210, oa=0.9934)
saved_best_iou=0.8535
```

---

## 2. Dataset Preparation

### LEVIR-CD (256×256)
Extract the 3 official zip files (`train.zip`, `val.zip`, `test.zip`) into `train/`, `val/`, and `test/` inside one folder, then run:
```powershell
python prepare_levir.py --src_dir "<path_to>/LEVIR CD" --dest_dir "<path_to>/LEVIR-CD256"
```

### WHU-CD (256×256)
Extract `Building change detection dataset add.zip` (which contains `1. The two-period image data`), then run:
```powershell
python prepare_whu.py --src_dir "<path_to>/WHU CD/1. The two-period image data" --dest_dir "<path_to>/WHU-CD256" --split_mode community --seed 42
```

---

## 3. Primary Training (200-Epoch Deeply Supervised BCE)

Default optimization: AdamW (`--lr 3e-4`, backbone at `0.1×`), cosine annealing with `--warmup_epochs 5`, `--amp` enabled, `--batch_size 8 --accum_steps 2` (effective batch size `16`), auxiliary supervision (`0.4` at `f3`, `0.2` at `f2`).

### LEVIR-CD (`84.55%` Test IoU)
```powershell
python train.py --exp_mode E0 --seed 1010 --epochs 200 --bce_weight 1.0 --dice_weight 0 --focal_weight 0 --lovasz_weight 0 --dataset_root "<path_to>/LEVIR-CD256" --output_dir outputs/CE_only
```

### WHU-CD (`88.25%` Test IoU)
```powershell
python train.py --exp_mode E0 --seed 1010 --epochs 200 --bce_weight 1.0 --dice_weight 0 --focal_weight 0 --lovasz_weight 0 --dataset_root "<path_to>/WHU-CD256" --output_dir outputs/WHU_CE_only_community
```

> **Low-VRAM GPUs (6 GB):** Replace `--batch_size 8 --accum_steps 2` with `--batch_size 4 --accum_steps 4` to halve peak VRAM while keeping effective batch size `16`.

---

## 4. Resuming Training from the Last Checkpoint

If a run is interrupted (sleep, reboot, or CUDA OOM), pass `--resume` pointing to `last_seed<seed>.ckpt` (restores model weights, AdamW state, cosine LR scheduler, AMP scaler, and `best_iou`):

```powershell
python train.py --exp_mode E0 --seed 1010 --epochs 200 --batch_size 4 --accum_steps 4 --bce_weight 1.0 --dice_weight 0 --focal_weight 0 --lovasz_weight 0 --dataset_root "<path_to>/WHU-CD256" --output_dir outputs/WHU_CE_only_community --resume outputs/WHU_CE_only_community/last_seed1010.ckpt
```

---

## 5. Ablation Experiments (`A1`–`A4` on LEVIR-CD)

All ablations use the exact same 200-epoch BCE recipe (`--seed 1010`):

| Mode | Configuration | Output Directory | Test IoU (%) |
| :--- | :--- | :--- | :---: |
| `E0` / `A0` | **Full ResCT-Former** | `outputs/CE_only/` | **84.55** |
| `A1` | w/o Cross-Temporal Attention (`C3`, `C4`) | `outputs/Ablation_CE/A1_NoCTA/` | 83.96 |
| `A2` | w/o PixelShuffle Decoder (`4×` Bilinear) | `outputs/Ablation_CE/A2_NoPixelShuffle/` | 84.10 |
| `A3` | w/o Deep Supervision (`f2`, `f3`) | `outputs/Ablation_CE/A3_NoDeepSup/` | 83.94 |
| `A4` | w/o CEFF (Raw Differencing) | `outputs/Ablation_CE/A4_NoCEFF/` | 83.56 |

Example command (swap `A1` for `A2`/`A3`/`A4`):
```powershell
python train.py --exp_mode A1 --seed 1010 --epochs 200 --bce_weight 1.0 --dice_weight 0 --focal_weight 0 --lovasz_weight 0 --dataset_root "<path_to>/LEVIR-CD256" --output_dir outputs/Ablation_CE/A1_NoCTA
```

---

## 6. Evaluation, Visualization & Profiling

### Single-Pass Test Evaluation
```powershell
# LEVIR-CD
python test.py --checkpoint outputs/CE_only/best_seed1010.ckpt --exp_mode E0 --dataset_root "<path_to>/LEVIR-CD256" --save_vis_dir outputs/CE_only/vis

# WHU-CD
python test.py --checkpoint outputs/WHU_CE_only_community/best_seed1010.ckpt --exp_mode E0 --dataset_root "<path_to>/WHU-CD256" --save_vis_dir outputs/WHU_CE_only_community/vis
```

### Interactive Single-Image Inference
Use [`inference.ipynb`](inference.ipynb) (`DATASET = "LEVIR"` or `"WHU"`, `EXP_MODE = "E0"`).

### Full Metrics & Complexity Profiling
```powershell
python Paper/evaluate_all.py
```

---

## 7. PowerShell Monitoring Commands

```powershell
# Last 10 epochs
Get-Content outputs/CE_only/trainE0_2.log -Tail 10

# Live follow (like tail -f)
Get-Content outputs/WHU_CE_only_community/trainE0_2.log -Wait -Tail 15

# Best validation IoU milestones
Select-String -Path "outputs/WHU_CE_only_community/trainE0_2.log" -Pattern "saved_best_iou" | Select-Object -Last 5
```
