"""
Aggregate parsed runs into per-condition statistics.

Reads:
  ~/thesis/results/analysis/all_runs.csv

Computes:
  - Mean idle power (across 15 baselines)
  - Idle-subtracted inference power and energy per run
  - Mean +/- std per (model, dataset) condition
  - Energy efficiency ratio (J per mAP point)

Produces:
  ~/thesis/results/analysis/per_condition.csv  (one row per model/dataset)
  ~/thesis/results/analysis/per_run_with_subtraction.csv  (idle-subtracted per run)
"""
import pandas as pd
from pathlib import Path

ANALYSIS_DIR = Path.home() / "thesis/results/analysis"
ALL_RUNS = ANALYSIS_DIR / "all_runs.csv"
OUT_PER_RUN = ANALYSIS_DIR / "per_run_with_subtraction.csv"
OUT_PER_COND = ANALYSIS_DIR / "per_condition.csv"

PUBLISHED_MAP_COCO = {
    "yolov8n": 0.366,
    "yolov5n": 0.275,
    "ssdlite": 0.213,
    "efficientdet_d0": 0.338,
    "yolox_nano": 0.258,
}

def main():
    df = pd.read_csv(ALL_RUNS)
    print(f"Loaded {len(df)} runs")

    # idle baseline
    idle = df[df["is_idle"] == True]
    inf = df[df["is_idle"] == False].copy()

    idle_pkg_w = idle["package_avg_w"].mean()
    idle_psys_w = idle["psys_avg_w"].mean()

    # idle subtraction
    inf["package_net_w"] = inf["package_avg_w"] - idle_pkg_w
    inf["psys_net_w"] = inf["psys_avg_w"] - idle_psys_w
    inf["package_net_energy_j"] = inf["package_net_w"] * inf["duration_s"]
    inf["psys_net_energy_j"] = inf["psys_net_w"] * inf["duration_s"]
    inf["per_image_package_net_mj"] = (inf["package_net_energy_j"] * 1000) / inf["n_inferences"]
    inf["per_image_psys_net_mj"] = (inf["psys_net_energy_j"] * 1000) / inf["n_inferences"]

    inf.to_csv(OUT_PER_RUN, index=False)
    print(f"\nWrote per-run with idle subtraction: {OUT_PER_RUN}")

    # aggregate per condition
    metrics = [
        "package_avg_w", "psys_avg_w",
        "package_net_w", "psys_net_w",
        "per_image_package_mj", "per_image_psys_mj",
        "per_image_package_net_mj", "per_image_psys_net_mj",
        "latency_ms_per_image", "throughput_imgs_per_s",
        "n_inferences", "duration_s", "temp_start_c", "temp_end_c",
    ]

    grouped = inf.groupby(["model", "dataset"])[metrics].agg(["mean", "std"]).round(3)

    grouped.columns = [f"{c[0]}_{c[1]}" for c in grouped.columns]
    grouped = grouped.reset_index()

    # Add efficiency ratio (J per mAP point)
    grouped["coco_published_map"] = grouped["model"].map(PUBLISHED_MAP_COCO)
    grouped["coco_efficiency_j_per_map"] = grouped.apply(
        lambda r: r["per_image_package_net_mj_mean"] / 1000 / r["coco_published_map"]
                  if r["dataset"] == "coco" and pd.notna(r["coco_published_map"])
                  else None,
        axis=1,
    )

    grouped.to_csv(OUT_PER_COND, index=False)
    print(f"Wrote per-condition aggregates: {OUT_PER_COND}")

    # summary
    for _, row in grouped.iterrows():
        j_per_img = row["per_image_package_net_mj_mean"] / 1000
        j_std = row["per_image_package_net_mj_std"] / 1000
        lat_mean = row["latency_ms_per_image_mean"]
        lat_std = row["latency_ms_per_image_std"]
        thr_mean = row["throughput_imgs_per_s_mean"]
        thr_std = row["throughput_imgs_per_s_std"]
        pw_mean = row["package_net_w_mean"]
        pw_std = row["package_net_w_std"]
        print(
            f"{row['model']:<20}"
            f"{row['dataset']:<10}"
            f"{j_per_img:.3f}+/-{j_std:.3f}  "
            f"{lat_mean:6.1f}+/-{lat_std:.1f}  "
            f"{thr_mean:6.1f}+/-{thr_std:.1f}  "
            f"{pw_mean:6.2f}+/-{pw_std:.2f}"
        )

    coco_only = grouped[grouped["dataset"] == "coco"].sort_values("coco_efficiency_j_per_map")
    for _, row in coco_only.iterrows():
        print(
            f"{row['model']:<20}"
            f"{row['coco_published_map']:<10.3f}"
            f"{row['per_image_package_net_mj_mean']/1000:<12.3f}"
            f"{row['coco_efficiency_j_per_map']:<14.3f}"
        )

    print(f"\nDone. Output: {ANALYSIS_DIR}")

if __name__ == "__main__":
    main()