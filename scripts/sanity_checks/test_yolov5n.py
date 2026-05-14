"""Sanity check for the anchor-based YOLOv5-nano."""
import torch
from pathlib import Path

print("Loading anchor-based YOLOv5-nano via torch.hub...")
model = torch.hub.load('ultralytics/yolov5', 'yolov5n', pretrained=True)
model.eval()

n_params = sum(p.numel() for p in model.parameters())
print(f"\nParameter count: {n_params:,}")
print("Published spec for anchor-based YOLOv5n: 1,867,405 params, 4.5 GFLOPs")
if n_params == 1867405:
    print("CONFIRMED: This is the original anchor-based YOLOv5-nano.")

print(f"Class count: {len(model.names)}")

coco_dir = Path.home() / "thesis/data/coco/val2017"
images = sorted(coco_dir.glob("*.jpg"))
img_path = images[0]
print(f"\nTesting on: {img_path.name}")

results = model(str(img_path))
results.print()

out_dir = Path.home() / "thesis/results"
out_dir.mkdir(exist_ok=True)
save_dir = out_dir / "yolov5n_original"
results.save(save_dir=str(save_dir))
print(f"\nSaved visualization in: {save_dir}/")