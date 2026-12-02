"""Preprocess raw LEVIR-CD (1024x1024) into non-overlapping 256x256 splits.

Reads extracted ``train/``, ``val/``, and ``test/`` folders (each containing
``A/``, ``B/``, and ``label/``) and tiles each 1024x1024 pair into 16
non-overlapping 256x256 PNG patches (7,120 train / 1,024 val / 2,048 test) in
the directory layout expected by ``dataset/levir_loader.py``.
"""

import argparse
from pathlib import Path

import cv2
from tqdm import tqdm


def _tile_split(src_split: Path, dest_split: Path, patch_size: int = 256) -> int:
    a_dir = src_split / "A"
    b_dir = src_split / "B"
    lbl_dir = src_split / "label"

    if not a_dir.is_dir():
        raise FileNotFoundError(f"Missing source directory: {a_dir}")

    for folder in ("A", "B", "label"):
        (dest_split / folder).mkdir(parents=True, exist_ok=True)

    img_paths = sorted(a_dir.glob("*.png"))
    if not img_paths:
        raise ValueError(f"No .png images found in {a_dir}")

    count = 0
    for img_path in tqdm(img_paths, desc=f"Tiling {src_split.name}"):
        fname = img_path.name
        stem = img_path.stem

        img_a = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        img_b = cv2.imread(str(b_dir / fname), cv2.IMREAD_COLOR)
        img_lbl = cv2.imread(str(lbl_dir / fname), cv2.IMREAD_GRAYSCALE)

        if img_a is None or img_b is None or img_lbl is None:
            raise FileNotFoundError(f"Missing A/B/label pair for {fname} in {src_split}")

        h, w = img_a.shape[:2]
        idx = 1
        for y in range(0, h - patch_size + 1, patch_size):
            for x in range(0, w - patch_size + 1, patch_size):
                patch_name = f"{stem}_{idx}.png"
                cv2.imwrite(str(dest_split / "A" / patch_name), img_a[y : y + patch_size, x : x + patch_size])
                cv2.imwrite(str(dest_split / "B" / patch_name), img_b[y : y + patch_size, x : x + patch_size])
                cv2.imwrite(str(dest_split / "label" / patch_name), img_lbl[y : y + patch_size, x : x + patch_size])
                idx += 1
                count += 1

    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Tile raw LEVIR-CD (1024x1024) into 256x256 splits.")
    parser.add_argument(
        "--src_dir",
        type=str,
        default=r"C:\Users\srush\OneDrive\Documents\Honors\Datasets\LEVIR CD",
        help="Path to extracted LEVIR-CD folder containing train/, val/, test/.",
    )
    parser.add_argument(
        "--dest_dir",
        type=str,
        default=r"C:\Users\srush\OneDrive\Documents\Honors\Datasets\LEVIR-CD256",
        help="Output directory for 256x256 train/val/test splits.",
    )
    parser.add_argument("--patch_size", type=int, default=256)
    args = parser.parse_args()

    src = Path(args.src_dir)
    dest = Path(args.dest_dir)

    for split in ("train", "val", "test"):
        n = _tile_split(src / split, dest / split, patch_size=args.patch_size)
        print(f"Saved {n} patches to {dest / split}")

    print(f"\nLEVIR-CD preprocessing complete! Dataset ready at: {dest}")


if __name__ == "__main__":
    main()
