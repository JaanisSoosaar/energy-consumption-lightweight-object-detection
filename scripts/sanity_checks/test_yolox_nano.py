"""Sanity check for YOLOX-Nano (corrected)."""
import sys
import torch
import cv2
import numpy as np
from pathlib import Path

yolox_root = Path.home() / "thesis/YOLOX"
sys.path.insert(0, str(yolox_root))

from yolox.exp import get_exp
from yolox.utils import postprocess
from yolox.data.data_augment import ValTransform
from yolox.data.datasets import COCO_CLASSES

exp_file = yolox_root / "exps/default/yolox_nano.py"
exp = get_exp(str(exp_file), None)

exp.test_conf = 0.25
exp.nmsthre = 0.45
test_size = (416, 416)

model = exp.get_model()
model.eval()

weights_path = Path.home() / "thesis/weights/yolox_nano/yolox_nano.pth"
ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["model"])

n_params = sum(p.numel() for p in model.parameters())
print(f"Parameter count: {n_params:,}")
print("Published spec for YOLOX-Nano: ~900,000 params")

coco_dir = Path.home() / "thesis/data/coco/val2017"
images = sorted(coco_dir.glob("*.jpg"))
img_path = images[0]
print(f"\nTesting on: {img_path.name}")

img_bgr = cv2.imread(str(img_path))
orig_h, orig_w = img_bgr.shape[:2]

# Letterbox-style preprocessing, preserves aspect ratio
ratio = min(test_size[0] / orig_h, test_size[1] / orig_w)
preproc = ValTransform(legacy=False)
img_proc, _ = preproc(img_bgr, None, test_size)
img_tensor = torch.from_numpy(img_proc).unsqueeze(0).float()

with torch.no_grad():
    outputs = model(img_tensor)
    outputs = postprocess(
        outputs,
        exp.num_classes,
        exp.test_conf,
        exp.nmsthre,
        class_agnostic=True,
    )

if outputs[0] is None:
    print("\nNo detections above threshold.")
else:
    detections = outputs[0].cpu().numpy()
    detections[:, :4] /= ratio

    print(f"\nDetections: {len(detections)}")
    img_display = img_bgr.copy()
    for det in detections:
        x1, y1, x2, y2, obj_conf, cls_conf, cls_id = det
        score = obj_conf * cls_conf
        cls_name = COCO_CLASSES[int(cls_id)]
        print(f"  {cls_name:20s}  score={score:.3f}  box=[{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")

        x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
        cv2.rectangle(img_display, (x1i, y1i), (x2i, y2i), (0, 0, 255), 2)
        label = f"{cls_name} {score:.2f}"
        cv2.putText(
            img_display, label, (x1i, max(y1i - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1,
        )

    out_dir = Path.home() / "thesis/results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "yolox_nano_test.jpg"
    cv2.imwrite(str(out_path), img_display)
    print(f"\nSaved visualization to: {out_path}")