"""Record SHA256 hashes for all 5 model checkpoints."""
import hashlib
from pathlib import Path
from datetime import datetime, timezone

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

home = Path.home()
candidates = {
    "SSDLite-MobileNetV3": [
        home / ".cache/torch/hub/checkpoints/ssdlite320_mobilenet_v3_large_coco-a79551df.pth",
    ],
    "YOLOv8-nano": [
        home / "thesis/yolov8n.pt",
        Path("yolov8n.pt"),
    ],
    "YOLOv5-nano (anchor-based)": [
        home / ".cache/torch/hub/ultralytics_yolov5_master/yolov5n.pt",
        home / "thesis/yolov5n.pt",
        Path("yolov5n.pt"),
    ],
    "YOLOX-Nano": [
        home / "thesis/weights/yolox_nano/yolox_nano.pth",
    ],
    "EfficientDet-D0": [
        home / "thesis/weights/efficientdet_d0/tf_efficientdet_d0_34-f153e0cf.pth",
    ],
}

date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
print(f"# Model Provenance — recorded {date}\n")
print(f"{'Model':28s}  {'Size':>10s}  Path / SHA256")
print("-" * 100)

for name, paths in candidates.items():
    found = None
    for p in paths:
        if p.exists():
            found = p
            break
    if found:
        size_mb = found.stat().st_size / 1024 / 1024
        h = sha256(found)
        print(f"{name:28s}  {size_mb:>8.2f}MB  {found}")
        print(f"{'':28s}  {'':>10s}  SHA256: {h}\n")
    else:
        print(f"{name:28s}  NOT FOUND. Checked: {[str(p) for p in paths]}\n")
