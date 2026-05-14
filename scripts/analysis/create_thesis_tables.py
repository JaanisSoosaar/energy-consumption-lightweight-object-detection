"""
Produces:
  ~/thesis/results/analysis/table_4_1_energy.csv
  ~/thesis/results/analysis/table_4_2_performance.csv
"""
import pandas as pd
from pathlib import Path

ANALYSIS_DIR = Path.home() / "thesis/results/analysis"
PER_COND = ANALYSIS_DIR / "per_condition.csv"

DISPLAY = {
    "yolov8n": "YOLOv8-nano",
    "yolov5n": "YOLOv5-nano",
    "ssdlite": "SSDLite-MobileNetV3",
    "efficientdet_d0": "EfficientDet-D0",
    "yolox_nano": "YOLOX-Nano",
}

# most to least efficient on COCO
MODEL_ORDER = ["yolox_nano", "yolov5n", "ssdlite", "yolov8n", "efficientdet_d0"]

COCO_PUBLISHED_MAP = {
    "yolov8n": 0.366,
    "yolov5n": 0.275,
    "ssdlite": 0.213,
    "efficientdet_d0": 0.338,
    "yolox_nano": 0.258,
}


def fmt(mean_mj, std_mj):
    """Format J/image as 'mean ± std' from milli-joule columns."""
    return f"{mean_mj/1000:.3f} ± {std_mj/1000:.3f}"


def fmt_ms(mean, std):
    return f"{mean:.1f} ± {std:.1f}"


def fmt_ips(mean, std):
    return f"{mean:.1f} ± {std:.1f}"


def main():
    df = pd.read_csv(PER_COND)
    print(f"Loaded {len(df)} (model, dataset) rows from {PER_COND}")

    rows_t1 = []  # Table 4.1: energy
    rows_t2 = []  # Table 4.2: performance

    for model in MODEL_ORDER:
        coco = df[(df["model"] == model) & (df["dataset"] == "coco")].iloc[0]
        kitti = df[(df["model"] == model) & (df["dataset"] == "kitti")].iloc[0]

        # Table 4.1
        rows_t1.append({
            "Model": DISPLAY[model],
            "COCO J/img": fmt(coco["per_image_package_net_mj_mean"],
                              coco["per_image_package_net_mj_std"]),
            "KITTI J/img": fmt(kitti["per_image_package_net_mj_mean"],
                               kitti["per_image_package_net_mj_std"]),
        })

        # Table 4.2
        rows_t2.append({
            "Model": DISPLAY[model],
            "COCO mAP": f"{COCO_PUBLISHED_MAP[model]:.3f}",
            "COCO Latency (ms)": fmt_ms(coco["latency_ms_per_image_mean"],
                                        coco["latency_ms_per_image_std"]),
            "COCO Throughput (img/s)": fmt_ips(coco["throughput_imgs_per_s_mean"],
                                                coco["throughput_imgs_per_s_std"]),
            "KITTI Latency (ms)": fmt_ms(kitti["latency_ms_per_image_mean"],
                                         kitti["latency_ms_per_image_std"]),
            "KITTI Throughput (img/s)": fmt_ips(kitti["throughput_imgs_per_s_mean"],
                                                 kitti["throughput_imgs_per_s_std"]),
        })

    t1 = pd.DataFrame(rows_t1)
    t2 = pd.DataFrame(rows_t2)

    out1 = ANALYSIS_DIR / "table_4_1_energy.csv"
    out2 = ANALYSIS_DIR / "table_4_2_performance.csv"
    t1.to_csv(out1, index=False)
    t2.to_csv(out2, index=False)

    print(f"\nWrote: {out1}")
    print(f"Wrote: {out2}")

    print("\n=== Table 4.1: Per-image energy consumption ===")
    print(t1.to_string(index=False))
    print("\n=== Table 4.2: Detection performance and timing ===")
    print(t2.to_string(index=False))


if __name__ == "__main__":
    main()