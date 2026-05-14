"""Per-model inference loops + dataset loaders for measurement runs."""
import sys
import time
from pathlib import Path

import torch
import numpy as np
import cv2

THESIS_ROOT = Path.home() / "thesis"
COCO_VAL_DIR = THESIS_ROOT / "data/coco/val2017"
KITTI_IMG_DIR = THESIS_ROOT / "data/kitti/training/image_2"
KITTI_VAL_SPLIT = THESIS_ROOT / "data/kitti/splits/val.txt"


def load_coco_val_paths():
    return sorted(COCO_VAL_DIR.glob("*.jpg"))


def load_kitti_val_paths():
    with open(KITTI_VAL_SPLIT) as f:
        ids = [line.strip() for line in f if line.strip()]
    return [KITTI_IMG_DIR / f"{img_id}.png" for img_id in ids]


# Per-model inference loops
# Each runs for at least duration_s, returns (n_inferences, n_loops, t_start, t_end)

def infer_yolov8n_loop(image_paths, duration_s):
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")

    n_inferences = 0
    n_loops = 0
    t_start = time.monotonic()
    while time.monotonic() - t_start < duration_s:
        for img_path in image_paths:
            if time.monotonic() - t_start >= duration_s:
                break
            model(str(img_path), verbose=False, imgsz=640)
            n_inferences += 1
        n_loops += 1
    return n_inferences, n_loops, t_start, time.monotonic()


def infer_yolov5n_loop(image_paths, duration_s):
    model = torch.hub.load('ultralytics/yolov5', 'yolov5n',
                           pretrained=True, verbose=False)
    model.eval()

    n_inferences = 0
    n_loops = 0
    t_start = time.monotonic()
    while time.monotonic() - t_start < duration_s:
        for img_path in image_paths:
            if time.monotonic() - t_start >= duration_s:
                break
            model(str(img_path), size=640)
            n_inferences += 1
        n_loops += 1
    return n_inferences, n_loops, t_start, time.monotonic()


def infer_ssdlite_loop(image_paths, duration_s):
    from torchvision.models.detection import (
        ssdlite320_mobilenet_v3_large,
        SSDLite320_MobileNet_V3_Large_Weights,
    )
    from torchvision.io import read_image

    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights)
    model.eval()

    n_inferences = 0
    n_loops = 0
    t_start = time.monotonic()
    with torch.no_grad():
        while time.monotonic() - t_start < duration_s:
            for img_path in image_paths:
                if time.monotonic() - t_start >= duration_s:
                    break
                img = read_image(str(img_path)).float() / 255.0
                model([img])
                n_inferences += 1
            n_loops += 1
    return n_inferences, n_loops, t_start, time.monotonic()


def infer_yolox_nano_loop(image_paths, duration_s):
    sys.path.insert(0, str(THESIS_ROOT / "YOLOX"))
    from yolox.exp import get_exp
    from yolox.utils import postprocess
    from yolox.data.data_augment import ValTransform

    exp = get_exp(str(THESIS_ROOT / "YOLOX/exps/default/yolox_nano.py"), None)
    exp.test_conf = 0.25
    exp.nmsthre = 0.45
    test_size = (416, 416)

    model = exp.get_model()
    model.eval()
    ckpt = torch.load(THESIS_ROOT / "weights/yolox_nano/yolox_nano.pth",
                      map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    preproc = ValTransform(legacy=False)

    n_inferences = 0
    n_loops = 0
    t_start = time.monotonic()
    with torch.no_grad():
        while time.monotonic() - t_start < duration_s:
            for img_path in image_paths:
                if time.monotonic() - t_start >= duration_s:
                    break
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue
                img_proc, _ = preproc(img_bgr, None, test_size)
                img_tensor = torch.from_numpy(img_proc).unsqueeze(0).float()
                outputs = model(img_tensor)
                postprocess(outputs, exp.num_classes, exp.test_conf,
                            exp.nmsthre, class_agnostic=False)
                n_inferences += 1
            n_loops += 1
    return n_inferences, n_loops, t_start, time.monotonic()


def infer_efficientdet_d0_loop(image_paths, duration_s):
    sys.path.insert(0, str(THESIS_ROOT / "efficientdet-pytorch"))
    from effdet import create_model

    weights_path = THESIS_ROOT / "weights/efficientdet_d0/tf_efficientdet_d0_34-f153e0cf.pth"
    model = create_model('tf_efficientdet_d0', bench_task='predict',
                         num_classes=90, pretrained=False,
                         checkpoint_path=str(weights_path))
    model.eval()

    input_size = 512
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    n_inferences = 0
    n_loops = 0
    t_start = time.monotonic()
    with torch.no_grad():
        while time.monotonic() - t_start < duration_s:
            for img_path in image_paths:
                if time.monotonic() - t_start >= duration_s:
                    break
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue
                orig_h, orig_w = img_bgr.shape[:2]
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                scale = min(input_size / orig_h, input_size / orig_w)
                new_h, new_w = int(orig_h * scale), int(orig_w * scale)
                img_resized = cv2.resize(img_rgb, (new_w, new_h))
                img_padded = np.zeros((input_size, input_size, 3), dtype=np.uint8)
                img_padded[:new_h, :new_w] = img_resized
                img_norm = (img_padded.astype(np.float32) / 255.0 - mean) / std
                img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float()
                img_scale = torch.tensor([1.0 / scale])
                img_size_t = torch.tensor([[orig_w, orig_h]], dtype=torch.float32)
                model(img_tensor, img_info={'img_scale': img_scale, 'img_size': img_size_t})
                n_inferences += 1
            n_loops += 1
    return n_inferences, n_loops, t_start, time.monotonic()