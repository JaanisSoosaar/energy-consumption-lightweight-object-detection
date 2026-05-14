"""Sanity check for EfficientDet-D0 (rwightman/efficientdet-pytorch)."""
import sys
import torch
import cv2
import numpy as np
from pathlib import Path

effdet_root = Path.home() / "thesis/efficientdet-pytorch"
sys.path.insert(0, str(effdet_root))

from effdet import create_model

# EfficientDet uses the original COCO 90-class indexing with gaps.
# This dict maps the model's output class_id directly to the class name.
COCO_ID_TO_NAME = {
    1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 5: 'airplane',
    6: 'bus', 7: 'train', 8: 'truck', 9: 'boat', 10: 'traffic light',
    11: 'fire hydrant', 13: 'stop sign', 14: 'parking meter', 15: 'bench',
    16: 'bird', 17: 'cat', 18: 'dog', 19: 'horse', 20: 'sheep',
    21: 'cow', 22: 'elephant', 23: 'bear', 24: 'zebra', 25: 'giraffe',
    27: 'backpack', 28: 'umbrella', 31: 'handbag', 32: 'tie', 33: 'suitcase',
    34: 'frisbee', 35: 'skis', 36: 'snowboard', 37: 'sports ball', 38: 'kite',
    39: 'baseball bat', 40: 'baseball glove', 41: 'skateboard', 42: 'surfboard', 43: 'tennis racket',
    44: 'bottle', 46: 'wine glass', 47: 'cup', 48: 'fork', 49: 'knife',
    50: 'spoon', 51: 'bowl', 52: 'banana', 53: 'apple', 54: 'sandwich',
    55: 'orange', 56: 'broccoli', 57: 'carrot', 58: 'hot dog', 59: 'pizza',
    60: 'donut', 61: 'cake', 62: 'chair', 63: 'couch', 64: 'potted plant',
    65: 'bed', 67: 'dining table', 70: 'toilet', 72: 'tv', 73: 'laptop',
    74: 'mouse', 75: 'remote', 76: 'keyboard', 77: 'cell phone', 78: 'microwave',
    79: 'oven', 80: 'toaster', 81: 'sink', 82: 'refrigerator', 84: 'book',
    85: 'clock', 86: 'vase', 87: 'scissors', 88: 'teddy bear', 89: 'hair drier',
    90: 'toothbrush'
}

print("Loading EfficientDet-D0...")

weights_path = Path.home() / "thesis/weights/efficientdet_d0/tf_efficientdet_d0_34-f153e0cf.pth"

model = create_model(
    'tf_efficientdet_d0',
    bench_task='predict',
    num_classes=90,  # COCO with empty slots, mapped to 80 actual classes
    pretrained=False,
    checkpoint_path=str(weights_path),
)
model.eval()

n_params = sum(p.numel() for p in model.parameters())
print(f"\nParameter count: {n_params:,}")
print("Published spec for EfficientDet-D0: ~3.9M params")

# test image
coco_dir = Path.home() / "thesis/data/coco/val2017"
images = sorted(coco_dir.glob("*.jpg"))
img_path = images[0]
print(f"\nTesting on: {img_path.name}")

img_bgr = cv2.imread(str(img_path))
orig_h, orig_w = img_bgr.shape[:2]

# EfficientDet-D0 uses 512x512 input
input_size = 512
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# Letterbox: scale preserving aspect ratio, then pad
scale = min(input_size / orig_h, input_size / orig_w)
new_h, new_w = int(orig_h * scale), int(orig_w * scale)
img_resized = cv2.resize(img_rgb, (new_w, new_h))

# Pad to square
img_padded = np.zeros((input_size, input_size, 3), dtype=np.uint8)
img_padded[:new_h, :new_w] = img_resized

# Normalize with ImageNet stats
img_float = img_padded.astype(np.float32) / 255.0
mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
img_norm = (img_float - mean) / std

img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float()

# Inference
print("Running inference...")
with torch.no_grad():
    img_info = torch.tensor([[orig_h, orig_w, scale, scale]], dtype=torch.float32)
    img_scale = torch.tensor([1.0 / scale])
    img_size = torch.tensor([[orig_w, orig_h]], dtype=torch.float32)
    detections = model(img_tensor, img_info={'img_scale': img_scale, 'img_size': img_size})

dets = detections[0].cpu().numpy()
threshold = 0.3
dets = dets[dets[:, 4] > threshold]

print(f"\nDetections above {threshold} confidence: {len(dets)}")
img_display = img_bgr.copy()
for det in dets:
    x1, y1, x2, y2, score, cls_id = det
    cls_name = COCO_ID_TO_NAME.get(int(cls_id), f"class_{int(cls_id)}")
    
    print(f"  {cls_name:20s}  score={score:.3f}  box=[{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")

    x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
    cv2.rectangle(img_display, (x1i, y1i), (x2i, y2i), (0, 0, 255), 2)
    cv2.putText(
        img_display, f"{cls_name} {score:.2f}",
        (x1i, max(y1i - 5, 15)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1,
    )

out_dir = Path.home() / "thesis/results"
out_dir.mkdir(exist_ok=True)
out_path = out_dir / "efficientdet_d0_test.jpg"
cv2.imwrite(str(out_path), img_display)
print(f"\nSaved visualization to: {out_path}")