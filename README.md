# Energy Consumption and Performance Evaluation of Lightweight Object Detection Models

BSc thesis, University of Tartu, Institute of Computer Science, 2026.  
**Author:** Jaanis Soosaar  
**Supervisor:** Hina Anwar, PhD

---

## Overview

This repository contains the measurement scripts, analysis code, and results for a BSc thesis comparing five lightweight object detection models on energy consumption, latency, throughput, and detection accuracy during CPU-only inference.

**Models compared:** YOLOv8-nano, YOLOv5-nano, SSDLite-MobileNetV3, EfficientDet-D0, YOLOX-Nano  
**Datasets:** COCO val2017 (accuracy + energy), KITTI val (energy + latency only)  
**Hardware:** HP EliteBook 840 G8, Intel Core i5-1135G7, 16 GB RAM, Ubuntu 24.04  
**Energy measurement:** Intel RAPL counters, polled at ~12 ms intervals  

The key finding is that YOLOX-Nano, YOLOv5-nano, and YOLOv8-nano form a Pareto-optimal front on energy vs accuracy. SSDLite-MobileNetV3 and EfficientDet-D0 are dominated under CPU-only conditions.

---

## Repository structure

```
├── scripts/
│   ├── measurement/          # RAPL sampler, inference wrappers, orchestrator
│   ├── analysis/             # Parsing, aggregation, plotting, table generation
│   ├── data_prep/            # KITTI-to-COCO conversion and verification
│   ├── evaluation/           # COCO mAP evaluation using pycocotools
│   └── sanity_checks/        # Per-model verification scripts
├── results/
│   ├── energy_runs/          # Raw RAPL CSVs and metadata JSONs (115 runs)
│   ├── analysis/             # Processed CSVs and per-condition aggregates
│   ├── coco_eval/            # mAP evaluation outputs and per-model prediction JSONs (existing results from thesis campaign)
│   └── figures/              # Thesis figures (PNG)
├── requirements.txt
└── README.md
```

---

## Reproducing the measurements

### 1. Prerequisites

- Ubuntu 22.04 or 24.04 on an Intel CPU with RAPL support
- Python 3.10+
- `sudo` access (required for system isolation steps)
- COCO val2017 images and annotations (download separately, see below)
- KITTI 2D object detection dataset (download separately, see below)

Install Python dependencies:

```bash
pip install -r requirements.txt
```

### 2. Download datasets

**COCO val2017:**
```bash
mkdir -p data/coco
# Images
wget http://images.cocodataset.org/zips/val2017.zip -P data/coco/
unzip data/coco/val2017.zip -d data/coco/
# Annotations
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip -P data/coco/
unzip data/coco/annotations_trainval2017.zip -d data/coco/
```

**KITTI 2D object detection:**  
Download `data_object_image_2.zip` and `data_object_label_2.zip` from https://www.cvlibs.net/datasets/kitti/eval_object.php  
Extract to `data/kitti/`.

### 3. Download model weights

| Model | Source | Version | SHA256 |
|---|---|---|---|
| YOLOv8-nano | [Ultralytics](https://github.com/ultralytics/ultralytics) | v8.4.45 (auto-downloaded) | f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36 |
| YOLOv5-nano | [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) | v7.0 | 4f180cf23ba0717ada0badd6c685026d73d48f184d00fc159c2641284b2ac0a3 |
| SSDLite-MobileNetV3 | torchvision | 0.25.0 (auto-downloaded) | a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2 |
| EfficientDet-D0 | [rwightman/efficientdet-pytorch](https://github.com/rwightman/efficientdet-pytorch) | v0.1 | f153e0cfe3c987981ab2d02ce32c8a5fa0b4092bc97abcf95c887e2e05bd4003 |
| YOLOX-Nano | [Megvii YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | 0.1.1rc0 | cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b |

YOLOv8 and SSDLite weights are downloaded automatically on first use. For the others, place the `.pth` files in `weights/efficientdet_d0/` and `weights/yolox_nano/` respectively.

### 4. Prepare KITTI dataset

Convert KITTI labels to COCO JSON format and create the 80/20 train/val split:

```bash
python scripts/data_prep/kitti_to_coco.py
python scripts/data_prep/verify_kitti_conversion.py  # optional visual check
```

### 5. Verify model weights

Run the sanity checks to confirm each model produces reasonable detections:

```bash
python scripts/sanity_checks/test_yolov8.py
python scripts/sanity_checks/test_yolov5n.py
python scripts/sanity_checks/test_ssdlite.py
python scripts/sanity_checks/test_efficientdet_d0.py
python scripts/sanity_checks/test_yolox_nano.py
```

Then evaluate COCO mAP to verify weights match published values (existing results from the thesis campaign are already in `results/coco_eval/` for reference - re-running will overwrite them):

```bash
python scripts/evaluation/eval_coco_map.py
```

### 6. Run the measurement campaign

The full campaign takes approximately 10 hours. It requires `sudo` for system isolation.

```bash
# Step 1: Isolate system (disables network, sets CPU governor, disables Turbo Boost)
sudo bash scripts/measurement/clean_slate.sh

# Step 2: Verify system state
bash scripts/measurement/preflight_check.sh

# Step 3: Run the full campaign (15 idle baselines + 100 inference runs)
bash scripts/measurement/run_full_campaign.sh

# Step 4: Restore normal system state
sudo bash scripts/measurement/restore_normal.sh
```

`run_full_campaign.sh` is an interactive script that guides you through thermal stabilization, an optional smoke test, and then the full campaign. It logs everything to `results/campaign_logs/`.

If you want to run the campaign steps manually without the orchestrator:

```bash
sudo bash scripts/measurement/clean_slate.sh
bash scripts/measurement/preflight_check.sh
bash scripts/measurement/run_all_measurements.sh
sudo bash scripts/measurement/restore_normal.sh
```

### 7. Analyze results

Once the measurement campaign is complete:

```bash
# Parse raw RAPL CSVs into per-run summaries
python scripts/analysis/parse_runs.py

# Aggregate runs, subtract idle baseline, compute per-condition stats
python scripts/analysis/aggregate_results.py

# Generate thesis figures
python scripts/analysis/make_plots.py

# Generate thesis tables
python scripts/analysis/create_thesis_tables.py
```

Output files are written to `results/analysis/` and `results/figures/`.

---

## Using the existing results

The raw measurement data from the thesis campaign is included in `results/energy_runs/` (115 RAPL CSV files + 115 metadata JSON files). To reproduce the analysis and figures from the thesis without re-running the full campaign:

```bash
python scripts/analysis/parse_runs.py
python scripts/analysis/aggregate_results.py
python scripts/analysis/make_plots.py
python scripts/analysis/create_thesis_tables.py
```

The processed aggregates are also already included in `results/analysis/` for reference.

---

## Scripts reference

**Measurement (`scripts/measurement/`)**

| Script | When to run | What it does |
|---|---|---|
| `clean_slate.sh` | Before campaign, requires `sudo` | Disables network, Turbo Boost, background services; sets CPU governor to performance |
| `preflight_check.sh` | After clean_slate, before campaign | Verifies system state and writes a timestamped log to `results/preflight_logs/` |
| `run_full_campaign.sh` | Main entry point | Interactive orchestrator: thermal stabilization, optional smoke test, full campaign, restore |
| `run_all_measurements.sh` | Called by run_full_campaign or manually | Runs 15 idle baselines + 100 inference runs with cooldowns |
| `run_measurement.py` | Called by run_all_measurements | Runs one measurement: starts RAPL sampler, runs inference loop, saves CSV + JSON |
| `rapl_sampler.py` | Called by run_measurement | Polls RAPL counters every ~12ms and writes timestamped readings to CSV |
| `inference_wrappers.py` | Imported by run_measurement | Per-model inference loops and dataset path loaders |
| `restore_normal.sh` | After campaign, requires `sudo` | Reverses clean_slate: re-enables network, turbo, services |

**Data preparation (`scripts/data_prep/`)**

| Script | When to run | What it does |
|---|---|---|
| `kitti_to_coco.py` | Once, before measurements | Converts KITTI labels to COCO JSON, creates 80/20 train/val split |
| `verify_kitti_conversion.py` | Optional, after kitti_to_coco | Draws converted boxes on 5 sample images for visual verification |

**Evaluation (`scripts/evaluation/`)**

| Script | When to run | What it does |
|---|---|---|
| `eval_coco_map.py` | Once per model, before campaign | Runs full COCO val2017 mAP evaluation using pycocotools |

**Sanity checks (`scripts/sanity_checks/`)**

| Script | When to run | What it does |
|---|---|---|
| `test_yolov8.py` etc. | Once per model, after downloading weights | Runs the model on a sample image and saves a detection visualization |

**Analysis (`scripts/analysis/`)**

| Script | When to run | What it does |
|---|---|---|
| `parse_runs.py` | After campaign | Parses raw RAPL CSVs, handles wraparound, produces `all_runs.csv` |
| `aggregate_results.py` | After parse_runs | Subtracts idle baseline, computes per-condition stats, produces `per_condition.csv` |
| `make_plots.py` | After aggregate_results | Generates thesis figures (Pareto, energy bar, efficiency ranking, latency) |
| `create_thesis_tables.py` | After aggregate_results | Generates thesis tables as CSV |

---

## RAPL measurement notes

- RAPL counters require read access to `/sys/class/powercap/intel-rapl/`. On most Linux systems this requires either root or a `chmod` applied by `clean_slate.sh`.
- The i5-1135G7 package domain wraps at ~262 J. `parse_runs.py` handles wraparound automatically.
- Results are most reliable as relative comparisons between models on the same hardware. Absolute joule values depend on the specific CPU and thermal state.
- All reported values are idle-subtracted: the mean idle baseline power (0.66 W ± 0.04 for package-0) is subtracted from each inference run.

---

## Not included in this repository

- COCO and KITTI datasets (download from original sources above)
- Model weights for EfficientDet-D0 and YOLOX-Nano (download links above)
- Development notes and draft files

---

## License

The code in this repository is released under the MIT License.  
The thesis document is available in the University of Tartu thesis registry.

---

## AI tool usage

The initial drafts of the measurement and analysis scripts in this repository were generated with the assistance of Claude (Anthropic). All scripts were reviewed, tested, debugged, and modified by the author before use in the final measurement campaign. The experimental design, methodology decisions, and data interpretation are the author's own work.