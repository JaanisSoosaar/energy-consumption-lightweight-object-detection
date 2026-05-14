"""
Generate plots for the thesis results chapter.

Reads 2 files:
  ~/thesis/results/analysis/per_condition.csv
  ~/thesis/results/analysis/per_run_with_subtraction.csv

Produces:
  ~/thesis/results/figures/*.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

ANALYSIS_DIR = Path.home() / "thesis/results/analysis"
FIG_DIR = Path.home() / "thesis/results/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PER_COND = ANALYSIS_DIR / "per_condition.csv"
PER_RUN = ANALYSIS_DIR / "per_run_with_subtraction.csv"

# Display names for plots
DISPLAY = {
    "yolov8n": "YOLOv8-nano",
    "yolov5n": "YOLOv5-nano",
    "ssdlite": "SSDLite-MobileNetV3",
    "efficientdet_d0": "EfficientDet-D0",
    "yolox_nano": "YOLOX-Nano",
}

# Distinct color per model
COLORS = {
    "yolov8n":         "#4477AA",  # blue
    "yolov5n":         "#EE6677",  # red
    "ssdlite":         "#228833",  # green
    "efficientdet_d0": "#CCBB44",  # yellow
    "yolox_nano":      "#AA3377",  # purple
}

# COCO published mAP for the Pareto plot
COCO_MAP = {
    "yolov8n": 0.366,
    "yolov5n": 0.275,
    "ssdlite": 0.213,
    "efficientdet_d0": 0.338,
    "yolox_nano": 0.258,
}

MODEL_ORDER = ["yolox_nano", "yolov5n", "ssdlite", "yolov8n", "efficientdet_d0"]


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linewidth": 0.5,
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def save_fig(fig, stem):
    """Save figure as PNG."""
    fig.savefig(FIG_DIR / f"{stem}.png")
    plt.close(fig)
    print(f"  saved: {stem}.png")


def find_pareto_front(points):
    """Return indices of Pareto-optimal points.

    For each point (energy, mAP), it's optimal if no other point has
    BOTH lower energy AND higher mAP.
    """
    n = len(points)
    optimal = []
    for i in range(n):
        e_i, m_i = points[i]
        dominated = False
        for j in range(n):
            if i == j:
                continue
            e_j, m_j = points[j]
            if e_j <= e_i and m_j >= m_i and (e_j < e_i or m_j > m_i):
                dominated = True
                break
        if not dominated:
            optimal.append(i)
    return optimal


def plot_pareto(per_cond, dataset_name, out_stem):
    df = per_cond[per_cond["dataset"] == dataset_name].copy()
    if dataset_name == "coco":
        df["map_value"] = df["model"].map(COCO_MAP)
        ylabel = "mAP@0.5:0.95 (published, COCO val2017)"
    else:
        return

    fig, ax = plt.subplots(figsize=(8, 5.5))

    # Determine Pareto-optimal points
    points = list(zip(df["per_image_package_net_mj_mean"] / 1000, df["map_value"]))
    pareto_idx = find_pareto_front(points)

    pareto_pts = sorted([points[i] for i in pareto_idx])
    if len(pareto_pts) >= 2:
        step_x, step_y = [pareto_pts[0][0]], [pareto_pts[0][1]]
        for i in range(1, len(pareto_pts)):
            step_x.extend([pareto_pts[i][0], pareto_pts[i][0]])
            step_y.extend([pareto_pts[i-1][1], pareto_pts[i][1]])
        ax.plot(step_x, step_y, "k--", lw=1.0, alpha=0.4, zorder=1,
                label="Pareto frontier")

    label_offsets = {
        "yolox_nano":      ( 0.030,  0.000),
        "yolov5n":         ( 0.030,  0.005),
        "yolov8n":         ( 0.040,  0.000),
        "ssdlite":         ( 0.040, -0.002),
        "efficientdet_d0": (-0.040,  0.000),
    }
    label_ha = {
        "yolox_nano":      "left",
        "yolov5n":         "left",
        "yolov8n":         "left",
        "ssdlite":         "left",
        "efficientdet_d0": "right",
    }

    for list_i, (idx, row) in enumerate(df.iterrows()):
        model = row["model"]
        e = row["per_image_package_net_mj_mean"] / 1000
        e_err = row["per_image_package_net_mj_std"] / 1000
        m = row["map_value"]
        is_pareto = list_i in pareto_idx

        marker = "o" if is_pareto else "X"
        size = 150 if is_pareto else 110
        edge = "black" if is_pareto else "dimgray"
        ax.errorbar(
            e, m, xerr=e_err,
            fmt=marker,
            markersize=np.sqrt(size),
            color=COLORS[model],
            markeredgecolor=edge,
            markeredgewidth=1.3,
            ecolor="gray",
            elinewidth=1,
            capsize=3,
            zorder=3,
        )

        ox, oy = label_offsets[model]
        ax.annotate(
            DISPLAY[model],
            xy=(e, m),
            xytext=(e + ox, m + oy),
            fontsize=10,
            ha=label_ha[model],
            va="bottom",
            zorder=4,
            fontweight="bold" if is_pareto else "normal",
        )

    ax.set_xlabel("Energy per image (J, idle-subtracted, package-0 domain)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"Energy–accuracy trade-off on {dataset_name.upper()} val2017\n"
                 f"(error bars: ±1 std across 10 repetitions)", fontsize=11)

    # Padding around data so labels fit
    x_min = df["per_image_package_net_mj_mean"].min() / 1000
    x_max = df["per_image_package_net_mj_mean"].max() / 1000
    y_min = df["map_value"].min()
    y_max = df["map_value"].max()
    ax.set_xlim(x_min - 0.1, x_max + 0.25)
    ax.set_ylim(y_min - 0.025, y_max + 0.025)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="lightgray",
                   markeredgecolor="black", markeredgewidth=1.3, markersize=10,
                   label="Pareto-optimal"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor="lightgray",
                   markeredgecolor="dimgray", markeredgewidth=1.3, markersize=10,
                   label="Dominated"),
        plt.Line2D([0], [0], color="k", linestyle="--", alpha=0.4,
                   label="Pareto frontier"),
    ]
    ax.legend(handles=handles, loc="lower right", framealpha=0.95)

    save_fig(fig, out_stem)

def plot_energy_per_image(per_cond):
    fig, ax = plt.subplots(figsize=(9, 5))

    n_models = len(MODEL_ORDER)
    x = np.arange(n_models)
    width = 0.35

    coco_vals = []
    kitti_vals = []
    coco_err = []
    kitti_err = []
    for m in MODEL_ORDER:
        row_c = per_cond[(per_cond["model"] == m) & (per_cond["dataset"] == "coco")].iloc[0]
        row_k = per_cond[(per_cond["model"] == m) & (per_cond["dataset"] == "kitti")].iloc[0]
        coco_vals.append(row_c["per_image_package_net_mj_mean"] / 1000)
        kitti_vals.append(row_k["per_image_package_net_mj_mean"] / 1000)
        coco_err.append(row_c["per_image_package_net_mj_std"] / 1000)
        kitti_err.append(row_k["per_image_package_net_mj_std"] / 1000)

    bars1 = ax.bar(x - width/2, coco_vals, width, yerr=coco_err,
                   label="COCO val2017", color="#4477AA", capsize=3)
    bars2 = ax.bar(x + width/2, kitti_vals, width, yerr=kitti_err,
                   label="KITTI val", color="#EE6677", capsize=3)

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in MODEL_ORDER], rotation=15, ha="right")
    ax.set_ylabel("Energy per image (J, idle-subtracted)")
    ax.set_title("Per-image inference energy across models and datasets")
    ax.legend()

    # Annotate bar values
    for bars, vals in [(bars1, coco_vals), (bars2, kitti_vals)]:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                    f"{v:.3f}", ha="center", fontsize=8)

    save_fig(fig, "energy_per_image")


def plot_latency_throughput(per_cond):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    n_models = len(MODEL_ORDER)
    x = np.arange(n_models)
    width = 0.35

    coco_lat, kitti_lat, coco_lat_err, kitti_lat_err = [], [], [], []
    coco_thr, kitti_thr, coco_thr_err, kitti_thr_err = [], [], [], []
    for m in MODEL_ORDER:
        c = per_cond[(per_cond["model"] == m) & (per_cond["dataset"] == "coco")].iloc[0]
        k = per_cond[(per_cond["model"] == m) & (per_cond["dataset"] == "kitti")].iloc[0]
        coco_lat.append(c["latency_ms_per_image_mean"])
        kitti_lat.append(k["latency_ms_per_image_mean"])
        coco_lat_err.append(c["latency_ms_per_image_std"])
        kitti_lat_err.append(k["latency_ms_per_image_std"])
        coco_thr.append(c["throughput_imgs_per_s_mean"])
        kitti_thr.append(k["throughput_imgs_per_s_mean"])
        coco_thr_err.append(c["throughput_imgs_per_s_std"])
        kitti_thr_err.append(k["throughput_imgs_per_s_std"])

    # Latency
    axes[0].bar(x - width/2, coco_lat, width, yerr=coco_lat_err,
                label="COCO val2017", color="#4477AA", capsize=3)
    axes[0].bar(x + width/2, kitti_lat, width, yerr=kitti_lat_err,
                label="KITTI val", color="#EE6677", capsize=3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([DISPLAY[m] for m in MODEL_ORDER], rotation=15, ha="right")
    axes[0].set_ylabel("Latency (ms / image)")
    axes[0].set_title("Inference latency")
    axes[0].legend()

    # Throughput
    axes[1].bar(x - width/2, coco_thr, width, yerr=coco_thr_err,
                label="COCO val2017", color="#4477AA", capsize=3)
    axes[1].bar(x + width/2, kitti_thr, width, yerr=kitti_thr_err,
                label="KITTI val", color="#EE6677", capsize=3)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([DISPLAY[m] for m in MODEL_ORDER], rotation=15, ha="right")
    axes[1].set_ylabel("Throughput (images / s)")
    axes[1].set_title("Inference throughput")
    axes[1].legend()

    save_fig(fig, "latency_throughput")


def plot_power_breakdown(per_cond):
    fig, ax = plt.subplots(figsize=(9, 5))
    n_models = len(MODEL_ORDER)
    x = np.arange(n_models)
    width = 0.2

    coco_pkg = []
    kitti_pkg = []
    coco_psys = []
    kitti_psys = []
    for m in MODEL_ORDER:
        c = per_cond[(per_cond["model"] == m) & (per_cond["dataset"] == "coco")].iloc[0]
        k = per_cond[(per_cond["model"] == m) & (per_cond["dataset"] == "kitti")].iloc[0]
        coco_pkg.append(c["package_net_w_mean"])
        kitti_pkg.append(k["package_net_w_mean"])
        coco_psys.append(c["psys_net_w_mean"])
        kitti_psys.append(k["psys_net_w_mean"])

    ax.bar(x - 1.5*width, coco_pkg, width, label="package COCO", color="#4477AA")
    ax.bar(x - 0.5*width, kitti_pkg, width, label="package KITTI", color="#88CCEE")
    ax.bar(x + 0.5*width, coco_psys, width, label="psys COCO", color="#EE6677")
    ax.bar(x + 1.5*width, kitti_psys, width, label="psys KITTI", color="#FFAABB")

    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[m] for m in MODEL_ORDER], rotation=15, ha="right")
    ax.set_ylabel("Net average power (W, idle-subtracted)")
    ax.set_title("Power consumption during inference (package vs psys domains)")
    ax.legend(loc="upper right", ncol=2)

    save_fig(fig, "power_breakdown")


def plot_efficiency_ranking(per_cond):
    coco = per_cond[per_cond["dataset"] == "coco"].copy()
    coco["j_per_map"] = coco["coco_efficiency_j_per_map"]
    coco = coco.sort_values("j_per_map")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    y = np.arange(len(coco))
    colors = [COLORS[m] for m in coco["model"]]
    bars = ax.barh(y, coco["j_per_map"], color=colors, edgecolor="black", linewidth=0.8)

    ax.set_yticks(y)
    ax.set_yticklabels([DISPLAY[m] for m in coco["model"]])
    ax.invert_yaxis()
    ax.set_xlabel("Energy per mAP point (J / mAP, lower is better)")
    ax.set_title("Energy efficiency ranking on COCO val2017")

    for bar, val in zip(bars, coco["j_per_map"]):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=10)

    ax.set_xlim(0, max(coco["j_per_map"]) * 1.15)
    save_fig(fig, "efficiency_ranking")


def main():
    setup_style()
    per_cond = pd.read_csv(PER_COND)
    print(f"Saving figures to {FIG_DIR}")

    plot_pareto(per_cond, "coco", "pareto_coco")
    plot_energy_per_image(per_cond)
    plot_latency_throughput(per_cond)
    plot_power_breakdown(per_cond)
    plot_efficiency_ranking(per_cond)

if __name__ == "__main__":
    main()