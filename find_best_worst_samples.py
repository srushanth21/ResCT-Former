#!/usr/bin/env python3
"""
find_best_worst_samples.py
==========================
Evaluates the trained ResCT-Former model across the entire LEVIR-CD dataset
(or a specified split) to identify the BEST 10 and WORST 10 performing images
that satisfy a target ground-truth change ratio (default: ~10% changed pixels, [7%, 13%]).

Features:
- Fast mask pre-filtering: Quickly identifies candidates with ~10% change before running deep inference.
- Multi-split support: Evaluates across the entire dataset (10,192 images) or individual splits.
- Complete per-image metrics: IoU, F1-score, Precision, Recall, Overall Accuracy, and GT/Pred change ratios.
- Comprehensive output storage:
    * best_worst_10_paths.json  (Structured JSON with exact file paths and metrics)
    * best_worst_10_results.csv (Summary table for Best 10 and Worst 10)
    * all_evaluated_candidates.csv (All evaluated candidate images)
    * best_worst_10_report.md   (Markdown report with formatted tables)
    * vis_best/ & vis_worst/    (5-panel visual comparison grids with color-coded error maps)
"""

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# Ensure workspace modules are importable
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from config import Config
from models.model import AdaptiveScratchFormerCD
from utils.train_utils import load_checkpoint


# ---------------------------------------------------------------------------
# Custom Dataset with Path Tracking
# ---------------------------------------------------------------------------

class CandidateEvaluationDataset(Dataset):
    """Dataset for inference that also returns file paths and IDs."""

    def __init__(
        self,
        samples: List[Dict[str, str]],
        img_size: Tuple[int, int] = (256, 256),
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ):
        self.samples = samples
        self.img_size = img_size
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]

        # Load RGB images (0 to 1)
        pre = cv2.imread(s["pre_path"], cv2.IMREAD_COLOR)
        if pre is None:
            raise FileNotFoundError(f"Missing pre image: {s['pre_path']}")
        pre = cv2.cvtColor(pre, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        post = cv2.imread(s["post_path"], cv2.IMREAD_COLOR)
        if post is None:
            raise FileNotFoundError(f"Missing post image: {s['post_path']}")
        post = cv2.cvtColor(post, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Load label mask (0 or 1)
        mask = cv2.imread(s["label_path"], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Missing label image: {s['label_path']}")
        mask = (mask > 0).astype(np.float32)

        # Resize if necessary
        if (pre.shape[0], pre.shape[1]) != self.img_size:
            pre = cv2.resize(pre, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_LINEAR)
            post = cv2.resize(post, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (self.img_size[1], self.img_size[0]), interpolation=cv2.INTER_NEAREST)

        # Standard normalization
        pre_norm = (pre - self.mean) / self.std
        post_norm = (post - self.mean) / self.std

        pre_t = torch.from_numpy(pre_norm).permute(2, 0, 1).float()
        post_t = torch.from_numpy(post_norm).permute(2, 0, 1).float()
        mask_t = torch.from_numpy(mask).unsqueeze(0).float()

        return {
            "pre": pre_t,
            "post": post_t,
            "mask": mask_t,
            "sample_id": s["sample_id"],
            "pre_path": s["pre_path"],
            "post_path": s["post_path"],
            "label_path": s["label_path"],
            "gt_change_ratio": s["gt_change_ratio"],
        }


# ---------------------------------------------------------------------------
# Helper: Collect & Pre-Filter Dataset Images
# ---------------------------------------------------------------------------

def collect_dataset_samples(
    dataset_root: str,
    split: str = "all",
    target_change: float = 0.10,
    tolerance: float = 0.03,
    min_change: Optional[float] = None,
    max_change: Optional[float] = None,
    prefilter: bool = True,
) -> Tuple[List[Dict[str, str]], int]:
    """Scans the dataset directory and identifies candidate samples within the target change ratio."""
    low_bound = min_change if min_change is not None else max(0.0, target_change - tolerance)
    high_bound = max_change if max_change is not None else min(1.0, target_change + tolerance)

    pre_dir = os.path.join(dataset_root, "A")
    post_dir = os.path.join(dataset_root, "B")
    label_dir = os.path.join(dataset_root, "label")
    list_dir = os.path.join(dataset_root, "list")

    if not os.path.isdir(pre_dir) or not os.path.isdir(label_dir):
        raise FileNotFoundError(f"Invalid dataset directory structure at {dataset_root}")

    # Determine files to inspect based on split
    if split.lower() in ("all", "entire", "full"):
        valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        filenames = [f for f in sorted(os.listdir(label_dir)) if os.path.splitext(f)[1].lower() in valid_exts]
    else:
        list_file = os.path.join(list_dir, f"{split.lower()}.txt")
        if not os.path.isfile(list_file):
            raise FileNotFoundError(f"Split file not found: {list_file}")
        with open(list_file, "r", encoding="utf-8") as f:
            filenames = [l.strip() for l in f if l.strip()]

    total_scanned = len(filenames)
    print(f"[*] Scanning {total_scanned} images in split '{split}'...")
    print(f"[*] Target changed pixel range: [{low_bound*100:.2f}%, {high_bound*100:.2f}%] (centered around {target_change*100:.1f}%)")

    candidates = []
    for fname in tqdm(filenames, desc="Filtering masks", leave=False):
        sample_id = os.path.splitext(fname)[0]
        lbl_p = os.path.join(label_dir, fname)
        pre_p = os.path.join(pre_dir, fname)
        post_p = os.path.join(post_dir, fname)

        if not os.path.isfile(lbl_p) or not os.path.isfile(pre_p) or not os.path.isfile(post_p):
            continue

        if prefilter:
            mask = cv2.imread(lbl_p, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            ratio = float(np.mean(mask > 0))
            if low_bound <= ratio <= high_bound:
                candidates.append({
                    "sample_id": sample_id,
                    "pre_path": os.path.abspath(pre_p),
                    "post_path": os.path.abspath(post_p),
                    "label_path": os.path.abspath(lbl_p),
                    "gt_change_ratio": ratio,
                })
        else:
            candidates.append({
                "sample_id": sample_id,
                "pre_path": os.path.abspath(pre_p),
                "post_path": os.path.abspath(post_p),
                "label_path": os.path.abspath(lbl_p),
                "gt_change_ratio": -1.0,
            })

    print(f"[+] Found {len(candidates)} candidate images ({len(candidates)/max(total_scanned, 1)*100:.2f}% of total) satisfying change criteria.")
    return candidates, total_scanned


# ---------------------------------------------------------------------------
# Per-Image Evaluation
# ---------------------------------------------------------------------------

@torch.inference_mode()
def evaluate_candidates(
    model: torch.nn.Module,
    candidates: List[Dict[str, str]],
    device: torch.device,
    batch_size: int = 16,
    num_workers: int = 2,
    threshold: float = 0.50,
) -> List[Dict]:
    """Runs batch inference and computes exact per-image segmentation metrics."""
    model.eval()
    dataset = CandidateEvaluationDataset(candidates)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    results = []
    autocast_enabled = (device.type == "cuda")

    for batch in tqdm(loader, desc="Model Inference", leave=True):
        pre = batch["pre"].to(device, non_blocking=True)
        post = batch["post"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)

        if autocast_enabled and hasattr(torch, "amp"):
            with torch.amp.autocast("cuda", enabled=True):
                logits = model(pre, post)
        else:
            logits = model(pre, post)

        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()

        # Compute per-image metrics
        bs = pre.size(0)
        for i in range(bs):
            p_i = preds[i, 0]
            m_i = mask[i, 0]

            tp = torch.sum((p_i == 1.0) & (m_i == 1.0)).item()
            fp = torch.sum((p_i == 1.0) & (m_i == 0.0)).item()
            fn = torch.sum((p_i == 0.0) & (m_i == 1.0)).item()
            tn = torch.sum((p_i == 0.0) & (m_i == 0.0)).item()

            total_pixels = tp + fp + fn + tn
            iou = (tp / (tp + fp + fn + 1e-7)) * 100.0
            f1 = ((2.0 * tp) / (2.0 * tp + fp + fn + 1e-7)) * 100.0
            precision = (tp / (tp + fp + 1e-7)) * 100.0
            recall = (tp / (tp + fn + 1e-7)) * 100.0
            oa = ((tp + tn) / max(total_pixels, 1)) * 100.0
            gt_ratio = ((tp + fn) / max(total_pixels, 1)) * 100.0
            pred_ratio = ((tp + fp) / max(total_pixels, 1)) * 100.0

            results.append({
                "sample_id": batch["sample_id"][i],
                "pre_path": batch["pre_path"][i],
                "post_path": batch["post_path"][i],
                "label_path": batch["label_path"][i],
                "iou": float(iou),
                "f1": float(f1),
                "precision": float(precision),
                "recall": float(recall),
                "oa": float(oa),
                "gt_change_percent": float(gt_ratio),
                "pred_change_percent": float(pred_ratio),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            })

    return results


# ---------------------------------------------------------------------------
# Visual 5-Panel Generator with High-Contrast Error Map
# ---------------------------------------------------------------------------

def generate_visual_panel(
    sample_info: Dict,
    model: torch.nn.Module,
    device: torch.device,
    threshold: float = 0.50,
) -> np.ndarray:
    """Creates a publication-quality 5-panel image: [Pre | Post | GT | Pred | Error Map]."""
    pre_raw = cv2.imread(sample_info["pre_path"], cv2.IMREAD_COLOR)
    post_raw = cv2.imread(sample_info["post_path"], cv2.IMREAD_COLOR)
    gt_raw = cv2.imread(sample_info["label_path"], cv2.IMREAD_GRAYSCALE)

    h, w = 256, 256
    pre_rgb = cv2.cvtColor(cv2.resize(pre_raw, (w, h)), cv2.COLOR_BGR2RGB)
    post_rgb = cv2.cvtColor(cv2.resize(post_raw, (w, h)), cv2.COLOR_BGR2RGB)
    gt_mask = (cv2.resize(gt_raw, (w, h), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)

    # Normalize for inference
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    pre_norm = ((pre_rgb.astype(np.float32) / 255.0) - mean) / std
    post_norm = ((post_rgb.astype(np.float32) / 255.0) - mean) / std

    pre_t = torch.from_numpy(pre_norm).permute(2, 0, 1).unsqueeze(0).float().to(device)
    post_t = torch.from_numpy(post_norm).permute(2, 0, 1).unsqueeze(0).float().to(device)

    with torch.inference_mode():
        logits = model(pre_t, post_t)
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        pred_mask = (prob > threshold).astype(np.uint8)

    # Build RGB representations of GT and Pred (Black = 0, White = 255)
    gt_vis = np.stack([gt_mask * 255] * 3, axis=-1)
    pred_vis = np.stack([pred_mask * 255] * 3, axis=-1)

    # Error Map:
    # TP (Green: [0, 200, 0])
    # FP (Red: [230, 30, 30])
    # FN (Blue: [30, 100, 240])
    # TN (White: [255, 255, 255])
    error_map = np.full((h, w, 3), 255, dtype=np.uint8)
    error_map[(pred_mask == 1) & (gt_mask == 1)] = [0, 200, 0]      # TP: Green
    error_map[(pred_mask == 1) & (gt_mask == 0)] = [230, 30, 30]    # FP: Red
    error_map[(pred_mask == 0) & (gt_mask == 1)] = [30, 100, 240]   # FN: Blue

    # Concatenate horizontally
    divider = np.full((h, 4, 3), 180, dtype=np.uint8)
    panel = np.concatenate([pre_rgb, divider, post_rgb, divider, gt_vis, divider, pred_vis, divider, error_map], axis=1)

    # Add header banner with metrics
    banner_h = 36
    banner = np.full((banner_h, panel.shape[1], 3), 245, dtype=np.uint8)
    text = (
        f"ID: {sample_info['sample_id']} | IoU: {sample_info['iou']:.2f}% | F1: {sample_info['f1']:.2f}% | "
        f"GT Change: {sample_info['gt_change_percent']:.2f}% | Pred: {sample_info['pred_change_percent']:.2f}%"
    )
    cv2.putText(banner, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)

    final_panel = np.concatenate([banner, panel], axis=0)
    # Convert to BGR for OpenCV saving
    return cv2.cvtColor(final_panel, cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Find Best and Worst 10 Images on LEVIR-CD with ~10% Change Ratio.")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default=Config().dataset_root,
        help="Root path of the LEVIR-CD256 dataset containing A, B, and label directories.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(CURRENT_DIR, "outputs", "CE_only", "best_seed1010.ckpt"),
        help="Path to trained model checkpoint (.ckpt).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="all",
        choices=["all", "entire", "test", "val", "train"],
        help="Dataset split to evaluate: 'all' (entire dataset, 10,192 images), 'test', 'val', or 'train'.",
    )
    parser.add_argument(
        "--target_change",
        type=float,
        default=0.10,
        help="Target changed pixel ratio in ground truth mask (default: 0.10 = 10%%).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.03,
        help="Tolerance range around target change ratio (default: 0.03 -> [7%%, 13%%]).",
    )
    parser.add_argument(
        "--min_change",
        type=float,
        default=None,
        help="Explicit minimum change ratio (overrides target_change - tolerance).",
    )
    parser.add_argument(
        "--max_change",
        type=float,
        default=None,
        help="Explicit maximum change ratio (overrides target_change + tolerance).",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="Number of best and worst samples to extract (default: 10).",
    )
    parser.add_argument(
        "--rank_by",
        type=str,
        default="iou",
        choices=["iou", "f1"],
        help="Metric to rank images by: 'iou' (default) or 'f1'.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for model inference.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
        help="Number of DataLoader workers.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Binary decision threshold on sigmoid probability (default: 0.50).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(CURRENT_DIR, "outputs", "best_worst_analysis"),
        help="Directory to save JSON, CSV, Markdown, and visualization results.",
    )
    parser.add_argument(
        "--save_vis",
        action="store_true",
        default=True,
        help="Generate and save side-by-side 5-panel visualization images for best and worst samples.",
    )
    parser.add_argument(
        "--no_prefilter",
        action="store_true",
        help="Disable fast mask pre-filtering and run model inference on all split images.",
    )
    args = parser.parse_args()

    # Fallback checkpoint search if default not found
    ckpt_path = args.checkpoint
    if not os.path.isfile(ckpt_path):
        candidates = [
            os.path.join(CURRENT_DIR, "outputs", "CE_only", "best_seed1010.ckpt"),
            os.path.join(CURRENT_DIR, "outputs", "E0_baseline", "best_seed1010.ckpt"),
            os.path.join(CURRENT_DIR, "outputs", "E0_baseline", "best.ckpt"),
            os.path.join(CURRENT_DIR, "..", "best_seed1010.ckpt"),
        ]
        for c in candidates:
            if os.path.isfile(c):
                ckpt_path = c
                break

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at '{args.checkpoint}' or fallback paths.")

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 78)
    print(f"ResCT-Former: Best & Worst {args.top_k} Analysis (~{args.target_change*100:.1f}% Change)")
    print("=" * 78)
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"Dataset Root: {args.dataset_root}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Split: {args.split}")
    print(f"Output Directory: {args.output_dir}")
    print("-" * 78)

    # 1. Collect & Pre-Filter candidates
    candidates, total_scanned = collect_dataset_samples(
        dataset_root=args.dataset_root,
        split=args.split,
        target_change=args.target_change,
        tolerance=args.tolerance,
        min_change=args.min_change,
        max_change=args.max_change,
        prefilter=not args.no_prefilter,
    )

    if len(candidates) == 0:
        print("[!] No images matched the change ratio criteria. Try broadening the tolerance.")
        return

    # 2. Build model and load checkpoint
    print(f"[*] Initializing model and loading weights from {os.path.basename(ckpt_path)}...")
    model = AdaptiveScratchFormerCD(embed_dim=256).to(device)
    ckpt_dict = load_checkpoint(ckpt_path, model)
    ckpt_epoch = ckpt_dict.get("epoch", "NA")
    ckpt_iou = ckpt_dict.get("best_iou", "NA")
    print(f"[+] Model loaded successfully (Epoch: {ckpt_epoch}, Checkpoint Val IoU: {ckpt_iou})")

    # 3. Run evaluation across candidates
    print(f"[*] Evaluating {len(candidates)} candidate images...")
    results = evaluate_candidates(
        model=model,
        candidates=candidates,
        device=device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        threshold=args.threshold,
    )

    # 4. Sort and select Best K and Worst K
    rank_key = args.rank_by.lower()
    results.sort(key=lambda x: x[rank_key], reverse=True)

    best_k = results[:args.top_k]
    # For worst, sort ascending
    worst_k = sorted(results[-args.top_k:], key=lambda x: x[rank_key], reverse=False)

    for rank, item in enumerate(best_k, 1):
        item["rank"] = rank
        item["category"] = "Best"
    for rank, item in enumerate(worst_k, 1):
        item["rank"] = rank
        item["category"] = "Worst"

    # 5. Save structured JSON
    json_path = os.path.join(args.output_dir, f"best_worst_{args.top_k}_paths.json")
    out_payload = {
        "metadata": {
            "checkpoint_path": os.path.abspath(ckpt_path),
            "checkpoint_epoch": ckpt_epoch,
            "dataset_root": os.path.abspath(args.dataset_root),
            "split": args.split,
            "total_split_images": total_scanned,
            "filtered_candidates_evaluated": len(results),
            "target_change_ratio": args.target_change,
            "tolerance": args.tolerance,
            "effective_change_range": [
                args.min_change if args.min_change is not None else max(0.0, args.target_change - args.tolerance),
                args.max_change if args.max_change is not None else min(1.0, args.target_change + args.tolerance),
            ],
            "ranking_metric": args.rank_by.upper(),
            "threshold": args.threshold,
        },
        "best_samples": best_k,
        "worst_samples": worst_k,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\n[+] Saved JSON results with full file paths to: {json_path}")

    # 6. Save CSV table
    csv_path = os.path.join(args.output_dir, f"best_worst_{args.top_k}_results.csv")
    csv_columns = [
        "Category", "Rank", "Sample_ID", f"{args.rank_by.upper()} (%)",
        "IoU (%)", "F1 (%)", "Precision (%)", "Recall (%)", "OA (%)",
        "GT_Change (%)", "Pred_Change (%)", "Pre_Path", "Post_Path", "Label_Path"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(csv_columns)
        for s in best_k:
            writer.writerow([
                "Best", s["rank"], s["sample_id"], f"{s[rank_key]:.2f}",
                f"{s['iou']:.2f}", f"{s['f1']:.2f}", f"{s['precision']:.2f}",
                f"{s['recall']:.2f}", f"{s['oa']:.2f}",
                f"{s['gt_change_percent']:.2f}", f"{s['pred_change_percent']:.2f}",
                s["pre_path"], s["post_path"], s["label_path"]
            ])
        for s in worst_k:
            writer.writerow([
                "Worst", s["rank"], s["sample_id"], f"{s[rank_key]:.2f}",
                f"{s['iou']:.2f}", f"{s['f1']:.2f}", f"{s['precision']:.2f}",
                f"{s['recall']:.2f}", f"{s['oa']:.2f}",
                f"{s['gt_change_percent']:.2f}", f"{s['pred_change_percent']:.2f}",
                s["pre_path"], s["post_path"], s["label_path"]
            ])
    print(f"[+] Saved CSV summary to: {csv_path}")

    # Also save all candidate evaluations for complete transparency
    all_csv_path = os.path.join(args.output_dir, "all_evaluated_candidates.csv")
    with open(all_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Sample_ID", "IoU (%)", "F1 (%)", "Precision (%)", "Recall (%)", "OA (%)", "GT_Change (%)", "Pred_Change (%)", "Pre_Path", "Post_Path", "Label_Path"])
        for s in results:
            writer.writerow([
                s["sample_id"], f"{s['iou']:.2f}", f"{s['f1']:.2f}", f"{s['precision']:.2f}",
                f"{s['recall']:.2f}", f"{s['oa']:.2f}", f"{s['gt_change_percent']:.2f}",
                f"{s['pred_change_percent']:.2f}", s["pre_path"], s["post_path"], s["label_path"]
            ])
    print(f"[+] Saved all {len(results)} evaluated candidates to: {all_csv_path}")

    # 7. Generate Visual Comparison Panels
    if args.save_vis:
        vis_best_dir = os.path.join(args.output_dir, "vis_best")
        vis_worst_dir = os.path.join(args.output_dir, "vis_worst")
        os.makedirs(vis_best_dir, exist_ok=True)
        os.makedirs(vis_worst_dir, exist_ok=True)

        print("\n[*] Generating visual 5-panel comparisons for Best 10...")
        for s in tqdm(best_k, desc="Vis Best", leave=False):
            panel = generate_visual_panel(s, model, device, threshold=args.threshold)
            out_p = os.path.join(vis_best_dir, f"rank_{s['rank']:02d}_{s['sample_id']}_iou_{s['iou']:.1f}.png")
            cv2.imwrite(out_p, panel)

        print("[*] Generating visual 5-panel comparisons for Worst 10...")
        for s in tqdm(worst_k, desc="Vis Worst", leave=False):
            panel = generate_visual_panel(s, model, device, threshold=args.threshold)
            out_p = os.path.join(vis_worst_dir, f"rank_{s['rank']:02d}_{s['sample_id']}_iou_{s['iou']:.1f}.png")
            cv2.imwrite(out_p, panel)

        print(f"[+] Saved Best 10 visualizations to: {vis_best_dir}")
        print(f"[+] Saved Worst 10 visualizations to: {vis_worst_dir}")

    # 8. Markdown Report
    report_path = os.path.join(args.output_dir, f"best_worst_{args.top_k}_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# ResCT-Former: Best & Worst {args.top_k} Analysis\n\n")
        f.write("### Evaluation Configuration\n")
        f.write(f"- **Model Checkpoint**: `{ckpt_path}` (Epoch {ckpt_epoch})\n")
        f.write(f"- **Evaluated Dataset Split**: `{args.split}` (Total Scanned: {total_scanned})\n")
        f.write(f"- **Target Change Ratio**: {args.target_change*100:.1f}% (Range: [{out_payload['metadata']['effective_change_range'][0]*100:.1f}%, {out_payload['metadata']['effective_change_range'][1]*100:.1f}%])\n")
        f.write(f"- **Candidate Images Evaluated**: {len(results)}\n")
        f.write(f"- **Ranking Metric**: {args.rank_by.upper()}\n\n")

        f.write(f"## Top {args.top_k} Best Performing Images\n\n")
        f.write("| Rank | Sample ID | IoU (%) | F1 (%) | Precision (%) | Recall (%) | GT Change (%) | Pred Change (%) | File Paths |\n")
        f.write("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n")
        for s in best_k:
            f.write(f"| {s['rank']} | `{s['sample_id']}` | **{s['iou']:.2f}%** | {s['f1']:.2f}% | {s['precision']:.2f}% | {s['recall']:.2f}% | {s['gt_change_percent']:.2f}% | {s['pred_change_percent']:.2f}% | [A]({s['pre_path']}) / [B]({s['post_path']}) |\n")

        f.write(f"\n## Top {args.top_k} Worst Performing Images\n\n")
        f.write("| Rank | Sample ID | IoU (%) | F1 (%) | Precision (%) | Recall (%) | GT Change (%) | Pred Change (%) | File Paths |\n")
        f.write("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |\n")
        for s in worst_k:
            f.write(f"| {s['rank']} | `{s['sample_id']}` | **{s['iou']:.2f}%** | {s['f1']:.2f}% | {s['precision']:.2f}% | {s['recall']:.2f}% | {s['gt_change_percent']:.2f}% | {s['pred_change_percent']:.2f}% | [A]({s['pre_path']}) / [B]({s['post_path']}) |\n")

    print(f"[+] Saved Markdown summary report to: {report_path}")

    # 9. Terminal summary printout
    print("\n" + "=" * 78)
    print(f"TOP {args.top_k} BEST PERFORMING IMAGES (~10% Changed Pixels):")
    print("-" * 78)
    print(f"{'Rank':<5} {'Sample ID':<18} {'IoU (%)':<10} {'F1 (%)':<10} {'Prec (%)':<10} {'Rec (%)':<10} {'GT Chg (%)':<12}")
    print("-" * 78)
    for s in best_k:
        print(f"#{s['rank']:<4} {s['sample_id']:<18} {s['iou']:<10.2f} {s['f1']:<10.2f} {s['precision']:<10.2f} {s['recall']:<10.2f} {s['gt_change_percent']:<12.2f}")

    print("\n" + "=" * 78)
    print(f"TOP {args.top_k} WORST PERFORMING IMAGES (~10% Changed Pixels):")
    print("-" * 78)
    print(f"{'Rank':<5} {'Sample ID':<18} {'IoU (%)':<10} {'F1 (%)':<10} {'Prec (%)':<10} {'Rec (%)':<10} {'GT Chg (%)':<12}")
    print("-" * 78)
    for s in worst_k:
        print(f"#{s['rank']:<4} {s['sample_id']:<18} {s['iou']:<10.2f} {s['f1']:<10.2f} {s['precision']:<10.2f} {s['recall']:<10.2f} {s['gt_change_percent']:<12.2f}")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
