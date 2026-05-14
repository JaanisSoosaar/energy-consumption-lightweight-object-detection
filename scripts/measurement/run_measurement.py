"""
Inference runner with energy measurement

Spawns the RAPL sampler as a subprocess, runs inference on a chosen
model + dataset for at least 3 minutes (looping the dataset if needed),
then stops the sampler and saves both the energy CSV and a metadata JSON.

Usage:
    python run_measurement.py --model yolov8n --dataset coco --rep 1 \
                              --duration 180 --output-dir ~/thesis/results/energy/

For idle baseline (no model):
    python run_measurement.py --idle --rep 1 --duration 180 \
                              --output-dir ~/thesis/results/energy/
"""
import argparse
import json
import subprocess
import sys
import time
import socket
from pathlib import Path

THESIS_ROOT = Path.home() / "thesis"
SAMPLER_PATH = THESIS_ROOT / "scripts/measurement/rapl_sampler.py"


def get_temperature():
    try:
        import re
        out = subprocess.check_output(["sensors"], text=True)
        m = re.search(r"Package id 0:\s+\+?(-?\d+\.?\d*)", out)
        if m:
            return float(m.group(1))
    except Exception:
        pass
    return None


def warmup_and_run_inference(model_name, dataset_name, duration_s):
    # Lazy imports so idle runs don't load model frameworks
    if model_name == "yolov8n":
        from inference_wrappers import infer_yolov8n_loop as infer_loop
    elif model_name == "yolov5n":
        from inference_wrappers import infer_yolov5n_loop as infer_loop
    elif model_name == "ssdlite":
        from inference_wrappers import infer_ssdlite_loop as infer_loop
    elif model_name == "yolox_nano":
        from inference_wrappers import infer_yolox_nano_loop as infer_loop
    elif model_name == "efficientdet_d0":
        from inference_wrappers import infer_efficientdet_d0_loop as infer_loop
    else:
        raise ValueError(f"Unknown model: {model_name}")

    if dataset_name == "coco":
        from inference_wrappers import load_coco_val_paths as load_paths
    elif dataset_name == "kitti":
        from inference_wrappers import load_kitti_val_paths as load_paths
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    image_paths = load_paths()
    print(f"Loaded {len(image_paths)} image paths")

    return infer_loop(image_paths, duration_s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["yolov8n", "yolov5n", "ssdlite",
                                            "yolox_nano", "efficientdet_d0"])
    parser.add_argument("--dataset", choices=["coco", "kitti"])
    parser.add_argument("--idle", action="store_true",
                        help="Idle baseline run (no model)")
    parser.add_argument("--rep", type=int, required=True,
                        help="Repetition number (1..N)")
    parser.add_argument("--duration", type=float, default=180.0,
                        help="Minimum duration in seconds (default 180)")
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    if not args.idle:
        if not args.model or not args.dataset:
            print("ERROR: --model and --dataset required unless --idle is set")
            return 1

    out_dir = Path(args.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.idle:
        run_label = f"idle_rep{args.rep:02d}"
    else:
        run_label = f"{args.model}_{args.dataset}_rep{args.rep:02d}"

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    rapl_csv = out_dir / f"{run_label}_{timestamp}_rapl.csv"
    meta_json = out_dir / f"{run_label}_{timestamp}_meta.json"

    print(f"Run: {run_label}")
    print(f"Output dir: {out_dir}")

    temp_start = get_temperature()
    print(f"CPU temp at start: {temp_start} C")

    # Start RAPL sampler as subprocess
    print("Starting RAPL sampler...")
    sampler_proc = subprocess.Popen([
        sys.executable, str(SAMPLER_PATH),
        "--duration", str(args.duration + 30),  # add buffer to ensure sampler runs until inference finishes
        "--output", str(rapl_csv),
    ])

    time.sleep(0.5)

    t_run_start = time.monotonic()
    wall_start = time.time()

    # Run inference
    if args.idle:
        print(f"Idle: sleeping for {args.duration}s")
        time.sleep(args.duration)
        n_inferences = 0
        n_loops = 0
    else:
        print(f"Running {args.model} on {args.dataset} for >={args.duration}s")
        n_inferences, n_loops, _, _ = warmup_and_run_inference(
            args.model, args.dataset, args.duration
        )
        print(f"Completed {n_inferences} inferences ({n_loops} dataset loops)")

    t_run_end = time.monotonic()
    wall_end = time.time()

    print("Stopping RAPL sampler...")
    sampler_proc.terminate()
    sampler_proc.wait(timeout=5)

    temp_end = get_temperature()
    print(f"CPU temp at end: {temp_end} C")

    meta = {
        "run_label": run_label,
        "timestamp": timestamp,
        "model": args.model if not args.idle else "idle",
        "dataset": args.dataset if not args.idle else "idle",
        "repetition": args.rep,
        "duration_requested_s": args.duration,
        "duration_actual_s": t_run_end - t_run_start,
        "wall_time_start": wall_start,
        "wall_time_end": wall_end,
        "n_inferences": n_inferences,
        "n_dataset_loops": n_loops,
        "temp_start_c": temp_start,
        "temp_end_c": temp_end,
        "hostname": socket.gethostname(),
        "rapl_csv": str(rapl_csv),
    }
    with open(meta_json, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata: {meta_json}")

    print(f"Done")
    return 0


if __name__ == "__main__":
    sys.exit(main())