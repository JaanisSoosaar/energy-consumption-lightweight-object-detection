"""
COCO val2017 mAP evaluation for the five lightweight models used in the thesis.

As model parameter use "yolov8n", "yolov5n", "ssdlite", "yolox_nano", or "efficientdet_d0".
Usage:
    python scripts/evaluation/eval_coco_map.py --model yolov8n
    python scripts/evaluation/eval_coco_map.py --model ssdlite --limit 50  (smoke test)

Outputs:
    results/coco_eval/<model>_predictions.json   - raw detections in COCO JSON
    results/coco_eval/<model>_map.txt            - pycocotools eval summary
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import numpy as np
import cv2
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

THESIS_ROOT = Path.home() / "thesis"
COCO_DIR = THESIS_ROOT / "data/coco"
COCO_IMG_DIR = COCO_DIR / "val2017"
COCO_ANN = COCO_DIR / "annotations/instances_val2017.json"
OUT_DIR = THESIS_ROOT / "results/coco_eval"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# COCO has 80 classes, but their official IDs run 1..90 and skip numbers.
# This list converts a model's 0..79 class index into the matching COCO ID.
COCO_80_TO_91 = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
]
assert len(COCO_80_TO_91) == 80


def infer_yolov8n(image_ids, image_paths):
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")
    detections = []
    errors = 0
    for img_id, img_path in tqdm(list(zip(image_ids, image_paths)), desc="YOLOv8n"):
        try:
            results = model(str(img_path), verbose=False, conf=0.001, iou=0.6, imgsz=640)
            r = results[0]
            if r.boxes is None or len(r.boxes) == 0:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append({
                    "image_id": img_id,
                    "category_id": COCO_80_TO_91[int(box.cls.item())],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(box.conf.item()),
                })
        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"\nWarning: error on {img_path}: {e}")
    if errors:
        print(f"Total errors: {errors}")
    return detections


def infer_yolov5n(image_ids, image_paths):
    model = torch.hub.load(
        "ultralytics/yolov5",
        "yolov5n",
        pretrained=True,
        verbose=False,
    )
    model.eval()
    model.conf = 0.001
    model.iou = 0.6
    detections = []
    errors = 0
    for img_id, img_path in tqdm(list(zip(image_ids, image_paths)), desc="YOLOv5n"):
        try:
            results = model(str(img_path), size=640)
            df = results.pandas().xyxy[0]
            for _, row in df.iterrows():
                x1, y1 = float(row['xmin']), float(row['ymin'])
                x2, y2 = float(row['xmax']), float(row['ymax'])
                detections.append({
                    "image_id": img_id,
                    "category_id": COCO_80_TO_91[int(row['class'])],
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(row['confidence']),
                })
        except Exception as e:
            errors += 1
            if errors <= 3:
                print(f"\nWarning: error on {img_path}: {e}")
    if errors:
        print(f"Total errors: {errors}")
    return detections


def infer_ssdlite(image_ids, image_paths):
    """SSDLite outputs torchvision's 91-class space with COCO IDs
    (0 = background, 1-90 follow original COCO IDs with gaps)."""
    from torchvision.models.detection import (
        ssdlite320_mobilenet_v3_large,
        SSDLite320_MobileNet_V3_Large_Weights,
    )
    from torchvision.io import read_image
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    model = ssdlite320_mobilenet_v3_large(weights=weights)
    model.eval()
    detections = []
    errors = 0
    valid_ids = set(COCO_80_TO_91)
    with torch.no_grad():
        for img_id, img_path in tqdm(list(zip(image_ids, image_paths)), desc="SSDLite"):
            try:
                img = read_image(str(img_path)).float() / 255.0
                preds = model([img])[0]
                for box, score, label in zip(preds["boxes"], preds["scores"], preds["labels"]):
                    if score < 0.001:
                        continue
                    cat_id = int(label.item())
                    if cat_id not in valid_ids:
                        continue
                    x1, y1, x2, y2 = box.tolist()
                    detections.append({
                        "image_id": img_id,
                        "category_id": cat_id,
                        "bbox": [x1, y1, x2 - x1, y2 - y1],
                        "score": float(score.item()),
                    })
            except Exception as e:
                errors += 1
                if errors <= 3:
                    print(f"\nWarning: error on {img_path}: {e}")
    if errors:
        print(f"Total errors: {errors}")
    return detections


def infer_yolox_nano(image_ids, image_paths):
    sys.path.insert(0, str(THESIS_ROOT / "YOLOX"))
    from yolox.exp import get_exp
    from yolox.utils import postprocess
    from yolox.data.data_augment import ValTransform

    exp = get_exp(str(THESIS_ROOT / "YOLOX/exps/default/yolox_nano.py"), None)
    exp.test_conf = 0.001
    exp.nmsthre = 0.65
    test_size = (416, 416)

    model = exp.get_model()
    model.eval()
    ckpt = torch.load(
        THESIS_ROOT / "weights/yolox_nano/yolox_nano.pth",
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(ckpt["model"])

    preproc = ValTransform(legacy=False)
    detections = []
    errors = 0
    with torch.no_grad():
        for img_id, img_path in tqdm(list(zip(image_ids, image_paths)), desc="YOLOX-Nano"):
            try:
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    raise IOError("cv2.imread returned None")
                orig_h, orig_w = img_bgr.shape[:2]
                ratio = min(test_size[0] / orig_h, test_size[1] / orig_w)
                img_proc, _ = preproc(img_bgr, None, test_size)
                img_tensor = torch.from_numpy(img_proc).unsqueeze(0).float()
                outputs = model(img_tensor)
                outputs = postprocess(
                    outputs,
                    exp.num_classes,
                    exp.test_conf,
                    exp.nmsthre,
                    class_agnostic=False,
                )
                if outputs[0] is None:
                    continue
                dets = outputs[0].cpu().numpy()
                dets[:, :4] /= ratio
                for det in dets:
                    x1, y1, x2, y2, obj_conf, cls_conf, cls_id = det
                    detections.append({
                        "image_id": img_id,
                        "category_id": COCO_80_TO_91[int(cls_id)],
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "score": float(obj_conf * cls_conf),
                    })
            except Exception as e:
                errors += 1
                if errors <= 3:
                    print(f"\nWarning: error on {img_path}: {e}")
    if errors:
        print(f"Total errors: {errors}")
    return detections


def infer_efficientdet_d0(image_ids, image_paths):
    """EfficientDet-D0 outputs COCO 1-90 IDs directly (sparse, with gaps)."""
    sys.path.insert(0, str(THESIS_ROOT / "efficientdet-pytorch"))
    from effdet import create_model

    weights_path = THESIS_ROOT / "weights/efficientdet_d0/tf_efficientdet_d0_34-f153e0cf.pth"
    model = create_model(
        "tf_efficientdet_d0",
        bench_task="predict",
        num_classes=90,
        pretrained=False,
        checkpoint_path=str(weights_path),
    )
    model.eval()

    input_size = 512
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    valid_ids = set(COCO_80_TO_91)

    detections = []
    errors = 0
    with torch.no_grad():
        for img_id, img_path in tqdm(list(zip(image_ids, image_paths)), desc="EfficientDet-D0"):
            try:
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    raise IOError("cv2.imread returned None")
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
                outputs = model(
                    img_tensor,
                    img_info={"img_scale": img_scale, "img_size": img_size_t},
                )
                dets = outputs[0].cpu().numpy()
                for det in dets:
                    x1, y1, x2, y2, score, cls_id = det
                    if score < 0.001:
                        continue
                    cat_id = int(cls_id)
                    if cat_id not in valid_ids:
                        continue
                    detections.append({
                        "image_id": img_id,
                        "category_id": cat_id,
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "score": float(score),
                    })
            except Exception as e:
                errors += 1
                if errors <= 3:
                    print(f"\nWarning: error on {img_path}: {e}")
    if errors:
        print(f"Total errors: {errors}")
    return detections


INFERENCE_FUNCTIONS = {
    "yolov8n": infer_yolov8n,
    "yolov5n": infer_yolov5n,
    "ssdlite": infer_ssdlite,
    "yolox_nano": infer_yolox_nano,
    "efficientdet_d0": infer_efficientdet_d0,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(INFERENCE_FUNCTIONS.keys()))
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="If set, evaluate only on first N images (for quick smoke testing)",
    )
    args = parser.parse_args()

    print(f"Loading COCO val2017 ground-truth from {COCO_ANN}")
    coco_gt = COCO(str(COCO_ANN))
    image_ids = sorted(coco_gt.getImgIds())
    if args.limit:
        image_ids = image_ids[:args.limit]
        print(f"LIMIT mode: evaluating on first {args.limit} images")

    image_paths = [COCO_IMG_DIR / coco_gt.loadImgs(i)[0]["file_name"] for i in image_ids]
    print(f"Total images: {len(image_ids)}")

    print(f"\nRunning {args.model}...")
    t_start = time.time()
    infer_fn = INFERENCE_FUNCTIONS[args.model]
    detections = infer_fn(image_ids, image_paths)
    t_elapsed = time.time() - t_start
    print(f"\nInference complete in {t_elapsed:.1f}s ({t_elapsed/len(image_ids):.3f}s/image)")
    print(f"Total detections: {len(detections)}")

    pred_path = OUT_DIR / f"{args.model}_predictions.json"
    with open(pred_path, "w") as f:
        json.dump(detections, f)
    print(f"Saved predictions to: {pred_path}")

    if not detections:
        print("ERROR: No detections; skipping mAP eval")
        return

    coco_dt = coco_gt.loadRes(str(pred_path))
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.imgIds = image_ids
    coco_eval.evaluate()
    coco_eval.accumulate()

    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        coco_eval.summarize()
    summary = buf.getvalue()
    print(summary)
    suffix = f"_limit{args.limit}" if args.limit else ""
    pred_path = OUT_DIR / f"{args.model}{suffix}_predictions.json"
    summary_path = OUT_DIR / f"{args.model}{suffix}_map.txt"
    with open(summary_path, "w") as f:
        f.write(f"Model: {args.model}\n")
        f.write(f"Images evaluated: {len(image_ids)}\n")
        f.write(f"Total detections: {len(detections)}\n")
        f.write(f"Inference time: {t_elapsed:.1f}s ({t_elapsed/len(image_ids):.6f}s/image)\n\n")

        # Original COCO summary (rounded)
        f.write("=== COCO summary (rounded to 3 decimals) ===\n")
        f.write(summary)

        # Full precision metrics
        f.write("\n=== Full precision metrics ===\n")
        names = [
            "mAP_50_95",
            "AP50",
            "AP75",
            "AP_small",
            "AP_medium",
            "AP_large",
            "AR@1",
            "AR@10",
            "AR@100",
            "AR_small",
            "AR_medium",
            "AR_large",
        ]

        for name, val in zip(names, coco_eval.stats):
            f.write(f"{name}: {val:.6f}\n")
    print(f"\nSaved mAP summary to: {summary_path}")
    print(f"\nKEY METRIC -- mAP@0.5:0.95 = {coco_eval.stats[0]:.4f}")


if __name__ == "__main__":
    main()