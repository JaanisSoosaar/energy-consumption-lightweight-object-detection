"""Sanity check for YOLOv8-nano."""
from ultralytics import YOLO
from pathlib import Path

print("Loading YOLOv8-nano...")
model = YOLO("yolov8n.pt")
print(f"Class count: {len(model.names)}")
print(f"First 10 classes: {[model.names[i] for i in range(10)]}")

coco_dir = Path.home() / "thesis/data/coco/val2017"
images = sorted(coco_dir.glob("*.jpg"))
img_path = images[0]
print(f"Testing on: {img_path.name}")

results = model(str(img_path))

result = results[0]
print(f"\nDetections: {len(result.boxes)}")
for box in result.boxes:
    cls_id = int(box.cls.item())
    score = box.conf.item()
    xyxy = box.xyxy[0].tolist()
    print(f"  {model.names[cls_id]:20s}  score={score:.3f}  box={xyxy}")

out_path = Path.home() / "thesis/results/yolov8_test.jpg"
result.save(filename=str(out_path))
print(f"\nSaved visualization to: {out_path}")