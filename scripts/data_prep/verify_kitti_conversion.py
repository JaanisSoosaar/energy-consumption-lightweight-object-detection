"""Visual sanity-check: draw converted boxes on a few KITTI val images."""
import json
import random
from pathlib import Path
import cv2

THESIS_ROOT = Path.home() / "thesis"
KITTI_ROOT = THESIS_ROOT / "data/kitti"
ANN_FILE = KITTI_ROOT / "annotations/instances_val.json"
IMAGES_DIR = KITTI_ROOT / "training/image_2"
OUT_DIR = THESIS_ROOT / "results/kitti_conversion_check"
OUT_DIR.mkdir(parents=True, exist_ok=True)

with open(ANN_FILE) as f:
    coco = json.load(f)

images_by_id = {img["id"]: img for img in coco["images"]}
anns_by_image = {}
for ann in coco["annotations"]:
    anns_by_image.setdefault(ann["image_id"], []).append(ann)

cat_names = {c["id"]: c["name"] for c in coco["categories"]}

# Pick 5 random images that have annotations
images_with_anns = [img_id for img_id in anns_by_image if anns_by_image[img_id]]
random.seed(0)
sample_ids = random.sample(images_with_anns, 5)

for img_id in sample_ids:
    img_info = images_by_id[img_id]
    img_path = IMAGES_DIR / img_info["file_name"]
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"Skipping {img_path}, could not read")
        continue

    for ann in anns_by_image[img_id]:
        x, y, w, h = ann["bbox"]
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        cls = cat_names[ann["category_id"]]
        color = (0, 255, 0) if cls == "person" else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, cls, (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    out_path = OUT_DIR / f"check_{img_info['file_name']}"
    cv2.imwrite(str(out_path), img)
    print(f"Saved {out_path}")

print(f"Saved 5 check images to {OUT_DIR}")