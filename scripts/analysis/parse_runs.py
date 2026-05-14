"""
All measurement runs into a single df.

Reads:
  ~/thesis/results/energy_runs/*_meta.json
  ~/thesis/results/energy_runs/*_rapl.csv

Produces:
  ~/thesis/results/analysis/all_runs.csv

Columns:
  run_label, model, dataset, repetition,
  duration_s, n_inferences, n_dataset_loops,
  package_energy_j, psys_energy_j,
  package_avg_w, psys_avg_w,
  per_image_package_mj, per_image_psys_mj,
  latency_ms_per_image, throughput_imgs_per_s,
  temp_start_c, temp_end_c
"""
import csv
import json
from pathlib import Path
import pandas as pd

RUNS_DIR = Path.home() / "thesis/results/energy_runs"
OUT_DIR = Path.home() / "thesis/results/analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def parse_rapl_csv(csv_path):
    """Parse a RAPL sampling CSV, handling counter wraparound.

    RAPL counters are integer microjoule counts that wrap at
    max_energy_range_uj (varies by domain and CPU). We read this
    value from sysfs at parse time. Energy is computed as the sum
    of per-sample positive deltas; on negative deltas (wraps),
    we add the appropriate WRAP value.
    """
    from pathlib import Path

    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 2:
        return None

    # Read the wrap point for each domain from sysfs
    # On this hardware: package-0 = intel-rapl:0, psys = intel-rapl:1
    rapl_root = Path("/sys/class/powercap")
    wrap_pkg, wrap_psys = None, None
    try:
        with open(rapl_root / "intel-rapl:0/max_energy_range_uj") as f:
            wrap_pkg = int(f.read().strip())
    except Exception:
        wrap_pkg = 2**32  # fallback
    try:
        with open(rapl_root / "intel-rapl:1/max_energy_range_uj") as f:
            wrap_psys = int(f.read().strip())
    except Exception:
        wrap_psys = 2**32

    first_t = int(rows[0]["monotonic_ns"])
    last_t = int(rows[-1]["monotonic_ns"])
    elapsed_s = (last_t - first_t) / 1e9

    def cumulative_energy(col, wrap_value):
        """Sum positive deltas; on negative delta, add one wrap."""
        if col not in rows[0]:
            return None
        total_uj = 0
        prev = int(rows[0][col])
        for r in rows[1:]:
            cur = int(r[col])
            delta = cur - prev
            if delta < 0:
                delta += wrap_value
            total_uj += delta
            prev = cur
        return total_uj / 1e6  # joules

    pkg_energy_j = cumulative_energy("package-0_uj", wrap_pkg)
    psys_energy_j = cumulative_energy("psys_uj", wrap_psys)

    return {
        "rapl_elapsed_s": elapsed_s,
        "package_energy_j": pkg_energy_j,
        "package_avg_w": pkg_energy_j / elapsed_s if pkg_energy_j and elapsed_s > 0 else None,
        "psys_energy_j": psys_energy_j,
        "psys_avg_w": (psys_energy_j / elapsed_s) if (psys_energy_j is not None and elapsed_s > 0) else None,
        "rapl_n_samples": len(rows),
    }

def parse_run(meta_path):
    """Parse one run's meta JSON + RAPL CSV. Returns dict or None on error."""
    with open(meta_path) as f:
        meta = json.load(f)

    rapl_csv = Path(meta["rapl_csv"])
    if not rapl_csv.exists():
        # try same dir as meta
        rapl_csv = meta_path.parent / Path(meta["rapl_csv"]).name
        if not rapl_csv.exists():
            return None

    rapl = parse_rapl_csv(rapl_csv)
    if rapl is None:
        return None

    n_inferences = meta.get("n_inferences", 0) or 0
    duration_s = meta.get("duration_actual_s", 0) or 0
    is_idle = meta.get("model") == "idle"

    record = {
        "run_label": meta.get("run_label"),
        "model": meta.get("model"),
        "dataset": meta.get("dataset"),
        "repetition": meta.get("repetition"),
        "is_idle": is_idle,
        "duration_s": duration_s,
        "n_inferences": n_inferences,
        "n_dataset_loops": meta.get("n_dataset_loops"),
        "temp_start_c": meta.get("temp_start_c"),
        "temp_end_c": meta.get("temp_end_c"),
        "rapl_csv": str(rapl_csv),
        **rapl,
    }

    # Per-image metrics (only meaningful for non-idle)
    if not is_idle and n_inferences > 0:
        record["per_image_package_mj"] = (record["package_energy_j"] * 1000) / n_inferences
        record["per_image_psys_mj"] = ((record["psys_energy_j"] * 1000) / n_inferences) if record["psys_energy_j"] else None
        record["latency_ms_per_image"] = (duration_s * 1000) / n_inferences
        record["throughput_imgs_per_s"] = n_inferences / duration_s if duration_s > 0 else None
    else:
        record["per_image_package_mj"] = None
        record["per_image_psys_mj"] = None
        record["latency_ms_per_image"] = None
        record["throughput_imgs_per_s"] = None

    return record


def main():
    print(f"Reading runs from: {RUNS_DIR}")
    meta_files = sorted(RUNS_DIR.glob("*_meta.json"))
    print(f"Found {len(meta_files)} meta files")

    records = []
    skipped = []
    for mf in meta_files:
        rec = parse_run(mf)
        if rec is None:
            skipped.append(str(mf.name))
            continue

        # Filter out smoke test runs (duration < 170s should be a real measurement)
        if rec["duration_s"] < 170:
            skipped.append(f"{mf.name} (duration={rec['duration_s']:.1f}s, smoke test)")
            continue

        records.append(rec)
    
    # debug: print skipped
    print(f"Parsed: {len(records)} valid runs")
    print(f"Skipped: {len(skipped)}")
    for s in skipped:
        print(f"  - {s}")

    df = pd.DataFrame(records)
    out_path = OUT_DIR / "all_runs.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved to: {out_path}")

    print(f"Idle: {(df['is_idle'] == True).sum()}, inference: {(df['is_idle'] == False).sum()}")

if __name__ == "__main__":
    main()