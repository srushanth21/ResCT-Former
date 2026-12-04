import copy
import os
import random
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset.levir_loader import LEVIRCDDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ModelEMA:
    """Exponential Moving Average (EMA) of model parameters and BN buffers."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(v.device, dtype=v.dtype), alpha=1.0 - d)
            else:
                v.copy_(msd[k])

    def state_dict(self) -> dict:
        return {
            "ema_state_dict": self.ema.state_dict(),
            "decay": self.decay,
            "updates": self.updates,
        }

    def load_state_dict(self, state: dict) -> None:
        if "ema_state_dict" in state:
            self.ema.load_state_dict(state["ema_state_dict"])
        else:
            self.ema.load_state_dict(state)
        self.decay = float(state.get("decay", self.decay))
        self.updates = int(state.get("updates", self.updates))


def get_dataloaders(
    dataset_root: str,
    img_size: Tuple[int, int],
    batch_size: int,
    num_workers: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = LEVIRCDDataset(dataset_root, split="train", img_size=img_size, augment=True)
    val_ds = LEVIRCDDataset(dataset_root, split="val", img_size=img_size, augment=False)
    test_ds = LEVIRCDDataset(dataset_root, split="test", img_size=img_size, augment=False)

    pw = num_workers > 0
    pf = 2 if pw else None
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, persistent_workers=pw, prefetch_factor=pf)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, persistent_workers=pw, prefetch_factor=pf)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, persistent_workers=pw, prefetch_factor=pf)
    return train_loader, val_loader, test_loader


def save_checkpoint(path: str, model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best_iou: float) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": int(epoch),
            "best_iou": float(best_iou),
        },
        path,
    )


def load_checkpoint(path: str, model: torch.nn.Module, optimizer: Optional[torch.optim.Optimizer] = None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    
    # Check for new format
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        if optimizer is not None and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    # Check for old format
    elif "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=False)
        if optimizer is not None and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
    # Assume raw state dict
    else:
        model.load_state_dict(ckpt, strict=True)
        
    return ckpt


def _to_uint8_rgb(t: torch.Tensor) -> np.ndarray:
    x = t.detach().cpu().clamp(0, 1).numpy()
    x = (x * 255.0).astype(np.uint8)
    x = np.transpose(x, (1, 2, 0))
    return x


def _to_uint8_mask(t: torch.Tensor) -> np.ndarray:
    x = t.detach().cpu().numpy()
    x = (x > 0.5).astype(np.uint8) * 255
    return x


def save_change_overlay(
    pre: torch.Tensor,
    post: torch.Tensor,
    pred_mask: torch.Tensor,
    gt_mask: Optional[torch.Tensor],
    out_path: str,
    alpha: float = 0.5,
) -> None:
    """Save a 5-panel visualization: pre, post, gt, pred, overlay."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    pre_img = _to_uint8_rgb(pre)
    post_img = _to_uint8_rgb(post)

    pred = _to_uint8_mask(pred_mask.squeeze(0))
    if gt_mask is not None:
        gt = _to_uint8_mask(gt_mask.squeeze(0))
    else:
        gt = np.zeros_like(pred)

    # overlay on post
    overlay = post_img.copy()
    red = np.zeros_like(overlay)
    red[..., 0] = 255

    pred_bool = pred > 0
    overlay[pred_bool] = (alpha * red[pred_bool] + (1 - alpha) * overlay[pred_bool]).astype(np.uint8)

    # Create a simple horizontal montage using cv2
    gt_rgb = cv2.cvtColor(gt, cv2.COLOR_GRAY2RGB)
    pred_rgb = cv2.cvtColor(pred, cv2.COLOR_GRAY2RGB)

    montage = np.concatenate([pre_img, post_img, gt_rgb, pred_rgb, overlay], axis=1)
    montage = cv2.cvtColor(montage, cv2.COLOR_RGB2BGR)
    cv2.imwrite(out_path, montage)
