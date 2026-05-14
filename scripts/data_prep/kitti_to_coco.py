"""
Convert KITTI 2D detection labels to COCO JSON format for evaluation with pycocotools.

Input:
  - KITTI training images: ~/thesis/data/kitti/training/image_2/*.png
  - KITTI training labels: ~/thesis/data/kitti/training/label_2/*.txt

Output:
  - Train/val split: ~/thesis/data/kitti/splits/{train,val}.txt
  - COCO JSON for val:  ~/thesis/data/kitti/annotations/instances_val.json

Class mapping (KITTI -> COCO IDs):
  - Car         -> COCO category 3 (car)
  - Pedestrian  -> COCO category 1 (person)
  - Cyclist     -> EXCLUDED (definitional mismatch with COCO)
  - All other KITTI classes (Van, Truck, Tram, Misc, Person_sitting,
    DontCare) -> EXCLUDED

"""

import json
import random
from pathlib import Path
from PIL import Image

# Paths
THESIS_ROOT = Path.home() / "thesis"
KITTI_ROOT = THESIS_ROOT / "data/kitti"
IMAGES_DIR = KITTI_ROOT / "training/image_2"
LABELS_DIR = KITTI_ROOT / "training/label_2"
SPLITS_DIR = KITTI_ROOT / "splits"
ANNOTATIONS_DIR = KITTI_ROOT / "annotations"

SPLITS_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

# Class mapping: KITTI class name -> COCO category ID
KITTI_TO_COCO = {
    "Car": 3,         # COCO car
    "Pedestrian": 1,  # COCO person
    # Everything else is excluded
}

COCO_CATEGORIES = [
    {"id": 1, "name": "person", "supercategory": "person"},
    {"id": 3, "name": "car", "supercategory": "vehicle"},
]

RANDOM_SEED = 42
TRAIN_RATIO = 0.8


def parse_kitti_label_line(line):
    """Parse one line of a KITTI label file.

    KITTI format (15 fields, space-separated):
      class truncated occluded alpha bbox_left bbox_top bbox_right bbox_bottom
      height width length x y z rotation_y

    We only need fields 0 (class) and 4-7 (2D bbox in pixel coordinates).
    Returns (class_name, x_left, y_top, x_right, y_bottom) or None if invalid.
    """
    parts = line.strip().split()
    if len(parts) < 8:
        return None
    cls = parts[0]
    try:
        x1 = float(parts[4])
        y1 = float(parts[5])
        x2 = float(parts[6])
        y2 = float(parts[7])
    except ValueError:
        return None
    return cls, x1, y1, x2, y2


def make_split():
    """Create 80/20 train/val split, return (train_ids, val_ids)."""
    label_files = sorted(LABELS_DIR.glob("*.txt"))
    image_ids = [f.stem for f in label_files]  # e.g. '000000', '000001', ...
    print(f"Found {len(image_ids)} labeled KITTI images")

    rng = random.Random(RANDOM_SEED)
    shuffled = image_ids.copy()
    rng.shuffle(shuffled)

    split_point = int(len(shuffled) * TRAIN_RATIO)
    train_ids = sorted(shuffled[:split_point])
    val_ids = sorted(shuffled[split_point:])

    # Save splits to disk for reproducibility
    with open(SPLITS_DIR / "train.txt", "w") as f:
        f.write("\n".join(train_ids) + "\n")
    with open(SPLITS_DIR / "val.txt", "w") as f:
        f.write("\n".join(val_ids) + "\n")

    print(f"Split: {len(train_ids)} train, {len(val_ids)} val (seed={RANDOM_SEED})")
    return train_ids, val_ids


def convert_split_to_coco_json(image_ids, output_path, split_name):
    """Build a COCO JSON file from a list of KITTI image IDs."""
    coco = {
        "info": {
            "description": f"KITTI 2D detection ({split_name} split), 2-class subset for COCO-pretrained evaluation",
            "split_seed": RANDOM_SEED,
            "split_ratio_train": TRAIN_RATIO,
        },
        "images": [],
        "annotations": [],
        "categories": COCO_CATEGORIES,
    }

    annotation_id = 1
    n_kept = 0
    n_skipped = 0
    skipped_classes = {}

    for idx, img_id in enumerate(image_ids):
        # COCO requires integer image_ids; KITTI uses zero-padded strings
        coco_image_id = int(img_id)

        # Load image to get actual dimensions (KITTI varies)
        img_path = IMAGES_DIR / f"{img_id}.png"
        if not img_path.exists():
            print(f"  WARNING: missing image {img_path}")
            continue

        with Image.open(img_path) as img:
            width, height = img.size

        coco["images"].append({
            "id": coco_image_id,
            "file_name": f"{img_id}.png",
            "width": width,
            "height": height,
        })

        # Read corresponding label file
        label_path = LABELS_DIR / f"{img_id}.txt"
        if not label_path.exists():
            continue

        with open(label_path) as f:
            for line in f:
                parsed = parse_kitti_label_line(line)
                if parsed is None:
                    continue
                cls, x1, y1, x2, y2 = parsed

                # Filter to mapped classes only
                if cls not in KITTI_TO_COCO:
                    skipped_classes[cls] = skipped_classes.get(cls, 0) + 1
                    n_skipped += 1
                    continue

                # Clamp to image boundaries (KITTI sometimes has negatives)
                x1 = max(0, min(x1, width))
                y1 = max(0, min(y1, height))
                x2 = max(0, min(x2, width))
                y2 = max(0, min(y2, height))

                w = x2 - x1
                h = y2 - y1
                if w <= 0 or h <= 0:
                    n_skipped += 1
                    continue

                coco["annotations"].append({
                    "id": annotation_id,
                    "image_id": coco_image_id,
                    "category_id": KITTI_TO_COCO[cls],
                    "bbox": [x1, y1, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                    "segmentation": [],
                })
                annotation_id += 1
                n_kept += 1

        if (idx + 1) % 1000 == 0:
            print(f"  Processed {idx + 1}/{len(image_ids)} images")

    with open(output_path, "w") as f:
        json.dump(coco, f)

    print(f"\n{split_name.upper()} split:")
    print(f"  Images:                {len(coco['images'])}")
    print(f"  Annotations kept:      {n_kept}")
    print(f"  Annotations skipped:   {n_skipped}")
    print(f"  Skipped class counts:  {skipped_classes}")
    print(f"  Saved to:              {output_path}")


def main():
    train_ids, val_ids = make_split()

    convert_split_to_coco_json(
        val_ids,
        ANNOTATIONS_DIR / "instances_val.json",
        "val",
    )
    print()

    convert_split_to_coco_json(
        train_ids,
        ANNOTATIONS_DIR / "instances_train.json",
        "train",
    )

if __name__ == "__main__":
    main()