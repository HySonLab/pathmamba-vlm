"""
Create a slide-level train/val split from SlideInstruct JSON files.

Usage:
  python scripts/create_val_split.py \
    --stage1 Data/SlideInstruct_train_stage1_caption.json \
    --stage2 Data/SlideInstruct_train_stage2_vqa.json \
    --val_ratio 0.05 \
    --seed 42 \
    --out_dir Data

Outputs:
  Data/stage1_train.json   (~95% of stage1 slides)
  Data/stage1_val.json     (~5%  of stage1 slides)
  Data/stage2_train.json   (VQA pairs for training slides only)
  Data/stage2_val.json     (VQA pairs for val slides only)
"""
import argparse
import json
import os
import random
from collections import defaultdict


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stage1", required=True, help="Stage 1 caption JSON")
    p.add_argument("--stage2", required=True, help="Stage 2 VQA JSON")
    p.add_argument("--val_ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", default="Data")
    return p.parse_args()


def slide_key(item: dict) -> str:
    """Extract a stable slide identifier from an item's image field."""
    images = item.get("image", [])
    if isinstance(images, str):
        images = [images]
    # Use the first image path's stem as the slide ID
    if images:
        return os.path.splitext(os.path.basename(images[0]))[0]
    return item.get("id", "")


def main():
    args = parse_args()
    random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    # Load stage1
    with open(args.stage1) as f:
        stage1 = json.load(f)
    print(f"Stage 1: {len(stage1)} items")

    # Collect unique slide IDs from stage1
    slide_ids = sorted({slide_key(item) for item in stage1})
    n_val = max(1, int(len(slide_ids) * args.val_ratio))
    random.shuffle(slide_ids)
    val_slides = set(slide_ids[:n_val])
    train_slides = set(slide_ids[n_val:])
    print(f"Val slides: {len(val_slides)} / Train slides: {len(train_slides)}")

    # Split stage1
    s1_train = [item for item in stage1 if slide_key(item) in train_slides]
    s1_val = [item for item in stage1 if slide_key(item) in val_slides]

    _write(s1_train, os.path.join(args.out_dir, "stage1_train.json"))
    _write(s1_val,   os.path.join(args.out_dir, "stage1_val.json"))

    # Load stage2
    with open(args.stage2) as f:
        stage2 = json.load(f)
    print(f"Stage 2: {len(stage2)} items")

    s2_train = [item for item in stage2 if slide_key(item) in train_slides]
    s2_val   = [item for item in stage2 if slide_key(item) in val_slides]

    _write(s2_train, os.path.join(args.out_dir, "stage2_train.json"))
    _write(s2_val,   os.path.join(args.out_dir, "stage2_val.json"))

    print("Done.")
    print(f"  stage1_train: {len(s1_train)}   stage1_val: {len(s1_val)}")
    print(f"  stage2_train: {len(s2_train)}   stage2_val: {len(s2_val)}")


def _write(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"  Written: {path} ({len(data)} items)")


if __name__ == "__main__":
    main()
