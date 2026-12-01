"""Preprocess the official WHU-CD dataset into 256x256 train/val/test splits.

Supports two split modes:
1. ``community`` (default): Combines the official train (21243x15354) and test
   (11265x15354) whole images into the full 32508x15354 scene, zero-pads to
   32512x15360 (127 x 60 = 7,620 non-overlapping 256x256 tiles), and splits
   them 80/10/10 into 6,096 train / 762 val / 762 test patches—matching the
   standard BIT / ChangeFormer / ScratchFormer WHU-CD-256 benchmark size.
2. ``geographic``: Keeps the official train and test regions strictly separate
   (90/10 train/val on the train region, test tiles only from the test region).

Uses the official cleaned ``change_label`` masks in both modes to avoid naive
building-mask XOR registration-shift artifacts.
"""

import argparse
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# Whole WHU-CD images exceed Pillow's default decompression bomb limit (~89M px).
Image.MAX_IMAGE_PIXELS = None


def _ensure_split_dirs(dest: Path) -> None:
    for split in ("train", "val", "test"):
        for folder in ("A", "B", "label"):
            (dest / split / folder).mkdir(parents=True, exist_ok=True)


def _run_community_split(src: Path, dest: Path, patch_size: int = 256, seed: int = 42) -> None:
    """Create the standard 6096 / 762 / 762 (80/10/10) WHU-CD-256 split."""
    train_pre_p = src / "2012" / "whole_image" / "train" / "image" / "2012_train.tif"
    test_pre_p = src / "2012" / "whole_image" / "test" / "image" / "2012_test.tif"
    train_post_p = src / "2016" / "whole_image" / "train" / "image" / "2016_train.tif"
    test_post_p = src / "2016" / "whole_image" / "test" / "image" / "2016_test.tif"
    train_lbl_p = src / "change_label" / "train" / "change_label.tif"
    test_lbl_p = src / "change_label" / "test" / "change_label.tif"

    for p in (train_pre_p, test_pre_p, train_post_p, test_post_p, train_lbl_p, test_lbl_p):
        if not p.is_file():
            raise FileNotFoundError(f"Required WHU-CD file not found: {p}")

    # Inspect dimensions without loading all 3 streams into RAM simultaneously.
    with Image.open(train_pre_p) as im_tr, Image.open(test_pre_p) as im_te:
        tr_w, tr_h = im_tr.size
        te_w, te_h = im_te.size

    if tr_h != te_h:
        raise ValueError(f"Height mismatch between train ({tr_h}) and test ({te_h}).")

    full_w = tr_w + te_w
    full_h = tr_h
    pad_w = math.ceil(full_w / patch_size) * patch_size
    pad_h = math.ceil(full_h / patch_size) * patch_size

    cols = pad_w // patch_size
    rows = pad_h // patch_size
    total_tiles = cols * rows

    boxes: list[tuple[int, int, int, int, str]] = []
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * patch_size, r * patch_size
            boxes.append((x0, y0, x0 + patch_size, y0 + patch_size, f"whu_{r:03d}_{c:03d}.png"))

    rng = random.Random(seed)
    indices = list(range(total_tiles))
    rng.shuffle(indices)

    n_train = int(round(total_tiles * 0.8))
    n_val = int(round(total_tiles * 0.1))
    split_map: dict[int, str] = {}
    for pos, idx in enumerate(indices):
        if pos < n_train:
            split_map[idx] = "train"
        elif pos < n_train + n_val:
            split_map[idx] = "val"
        else:
            split_map[idx] = "test"

    print(
        f"Community split: scene={full_w}x{full_h} -> padded={pad_w}x{pad_h} "
        f"({cols}x{rows} = {total_tiles} tiles) -> "
        f"train={n_train}, val={n_val}, test={total_tiles - n_train - n_val}"
    )

    _ensure_split_dirs(dest)

    # Process one modality at a time to keep peak RAM usage low.
    def _process_rgb(tr_path: Path, te_path: Path, subfolder: str, desc: str) -> None:
        canvas = Image.new("RGB", (pad_w, pad_h), (0, 0, 0))
        with Image.open(tr_path) as im_tr:
            canvas.paste(im_tr.convert("RGB"), (0, 0))
        with Image.open(te_path) as im_te:
            canvas.paste(im_te.convert("RGB"), (tr_w, 0))

        for idx, (x0, y0, x1, y1, fname) in enumerate(tqdm(boxes, desc=desc)):
            split = split_map[idx]
            canvas.crop((x0, y0, x1, y1)).save(dest / split / subfolder / fname)

    _process_rgb(train_pre_p, test_pre_p, "A", "Cropping 2012 (A)")
    _process_rgb(train_post_p, test_post_p, "B", "Cropping 2016 (B)")

    # Process binary change labels.
    lbl_canvas = np.zeros((pad_h, pad_w), dtype=np.uint8)
    with Image.open(train_lbl_p) as im_tr_lbl:
        lbl_canvas[:tr_h, :tr_w] = (np.asarray(im_tr_lbl) > 0).astype(np.uint8) * 255
    with Image.open(test_lbl_p) as im_te_lbl:
        lbl_canvas[:te_h, tr_w:full_w] = (np.asarray(im_te_lbl) > 0).astype(np.uint8) * 255

    for idx, (x0, y0, x1, y1, fname) in enumerate(tqdm(boxes, desc="Cropping labels")):
        split = split_map[idx]
        patch = lbl_canvas[y0:y1, x0:x1]
        Image.fromarray(patch, mode="L").save(dest / split / "label" / fname)


def _crop_geographic_split(
    pre_path: Path,
    post_path: Path,
    label_path: Path,
    dest_dir: Path,
    split_name: str,
    patch_size: int = 256,
    val_ratio: float = 0.0,
    seed: int = 42,
) -> None:
    """Crop a single whole-image geographic split without cross-region mixing."""
    for p in (pre_path, post_path, label_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required WHU-CD file not found: {p}")

    print(f"\nLoading '{split_name}' whole images...")
    pre_img = Image.open(pre_path).convert("RGB")
    post_img = Image.open(post_path).convert("RGB")
    lbl_img = Image.open(label_path)

    if pre_img.size != post_img.size or pre_img.size != lbl_img.size:
        raise ValueError(
            f"Size mismatch in {split_name}: "
            f"2012={pre_img.size}, 2016={post_img.size}, label={lbl_img.size}"
        )

    width, height = pre_img.size
    lbl_arr = (np.asarray(lbl_img) > 0).astype(np.uint8) * 255

    boxes = [
        (x, y, x + patch_size, y + patch_size)
        for y in range(0, height - patch_size + 1, patch_size)
        for x in range(0, width - patch_size + 1, patch_size)
    ]

    if split_name == "train" and val_ratio > 0.0:
        indices = list(range(len(boxes)))
        random.Random(seed).shuffle(indices)
        val_set = set(indices[: int(round(len(boxes) * val_ratio))])
        for sub in ("train", "val"):
            for folder in ("A", "B", "label"):
                (dest_dir / sub / folder).mkdir(parents=True, exist_ok=True)
        for idx, (x0, y0, x1, y1) in enumerate(tqdm(boxes, desc="Cropping train/val")):
            sub = "val" if idx in val_set else "train"
            fname = f"whu_{split_name}_{y0}_{x0}.png"
            pre_img.crop((x0, y0, x1, y1)).save(dest_dir / sub / "A" / fname)
            post_img.crop((x0, y0, x1, y1)).save(dest_dir / sub / "B" / fname)
            Image.fromarray(lbl_arr[y0:y1, x0:x1], mode="L").save(dest_dir / sub / "label" / fname)
    else:
        for folder in ("A", "B", "label"):
            (dest_dir / split_name / folder).mkdir(parents=True, exist_ok=True)
        for x0, y0, x1, y1 in tqdm(boxes, desc=f"Cropping {split_name}"):
            fname = f"whu_{split_name}_{y0}_{x0}.png"
            pre_img.crop((x0, y0, x1, y1)).save(dest_dir / split_name / "A" / fname)
            post_img.crop((x0, y0, x1, y1)).save(dest_dir / split_name / "B" / fname)
            Image.fromarray(lbl_arr[y0:y1, x0:x1], mode="L").save(dest_dir / split_name / "label" / fname)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess official WHU-CD into LEVIR-CD256 directory layout."
    )
    parser.add_argument(
        "--src_dir",
        type=str,
        default=r"C:\Users\srush\OneDrive\Documents\Honors\Datasets\WHU CD\1. The two-period image data",
        help="Path to '1. The two-period image data' inside WHU CD.",
    )
    parser.add_argument(
        "--dest_dir",
        type=str,
        default=r"C:\Users\srush\OneDrive\Documents\Honors\Datasets\WHU-CD256",
        help="Output directory for 256x256 train/val/test splits.",
    )
    parser.add_argument(
        "--split_mode",
        type=str,
        choices=["community", "geographic"],
        default="community",
        help="'community' produces the standard 6096/762/762 80/10/10 split; 'geographic' keeps train/test regions separate.",
    )
    parser.add_argument("--patch_size", type=int, default=256)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    src = Path(args.src_dir)
    dest = Path(args.dest_dir)

    if args.split_mode == "community":
        _run_community_split(src, dest, patch_size=args.patch_size, seed=args.seed)
    else:
        _crop_geographic_split(
            pre_path=src / "2012" / "whole_image" / "train" / "image" / "2012_train.tif",
            post_path=src / "2016" / "whole_image" / "train" / "image" / "2016_train.tif",
            label_path=src / "change_label" / "train" / "change_label.tif",
            dest_dir=dest,
            split_name="train",
            patch_size=args.patch_size,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
        _crop_geographic_split(
            pre_path=src / "2012" / "whole_image" / "test" / "image" / "2012_test.tif",
            post_path=src / "2016" / "whole_image" / "test" / "image" / "2016_test.tif",
            label_path=src / "change_label" / "test" / "change_label.tif",
            dest_dir=dest,
            split_name="test",
            patch_size=args.patch_size,
            val_ratio=0.0,
            seed=args.seed,
        )

    print(f"\nWHU-CD preprocessing complete! Dataset ready at: {dest}")


if __name__ == "__main__":
    main()
