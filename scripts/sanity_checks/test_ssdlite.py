"""
Sanity check: load SSDLite-MobileNetV3, run on one COCO image,
print detections and save a visualization.
"""
import torch
from torchvision.models.detection import (
    ssdlite320_mobilenet_v3_large,
    SSDLite320_MobileNet_V3_Large_Weights,
)
from torchvision.io import read_image
from torchvision.utils import draw_bounding_boxes
from torchvision.transforms.functional import to_pil_image
from pathlib import Path

COCO_CLASSES = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1.meta["categories"]

print("Loading SSDLite-MobileNetV3...")
weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
model = ssdlite320_mobilenet_v3_large(weights=weights)
model.eval()
print(f"Model loaded. Class count: {len(COCO_CLASSES)}")

coco_dir = Path.home() / "thesis/data/coco/val2017"
images = sorted(coco_dir.glob("*.jpg"))
print(f"Found {len(images)} COCO val images")
img_path = images[0]
print(f"Testing on: {img_path.name}")

img = read_image(str(img_path))
img_float = img.float() / 255.0
img_batch = img_float.unsqueeze(0)

print("Running inference...")
with torch.no_grad():
    predictions = model(img_batch)

pred = predictions[0]
boxes = pred["boxes"]
scores = pred["scores"]
labels = pred["labels"]

threshold = 0.5
keep = scores > threshold
boxes = boxes[keep]
scores = scores[keep]
labels = labels[keep]

print(f"\nDetections above {threshold} confidence: {len(boxes)}")
for box, score, label in zip(boxes, scores, labels):
    cls_name = COCO_CLASSES[label.item()]
    print(f"  {cls_name:20s}  score={score.item():.3f}  box={box.tolist()}")

label_names = [COCO_CLASSES[l.item()] for l in labels]
img_with_boxes = draw_bounding_boxes(
    img, boxes, labels=label_names, colors="red", width=3
)
out_dir = Path.home() / "thesis/results"
out_dir.mkdir(exist_ok=True)
out_path = out_dir / "ssdlite_test.jpg"
to_pil_image(img_with_boxes).save(out_path)
print(f"\nSaved visualization to: {out_path}")