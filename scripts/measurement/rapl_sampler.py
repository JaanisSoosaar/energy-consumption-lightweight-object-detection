"""
RAPL energy sampler. Polls Intel RAPL counters at ~12ms intervals
and writes timestamped readings to CSV. Run as a subprocess alongside
the inference loop. Wrap handling is done in post-processing.
"""
import argparse
import csv
import os
import time
from pathlib import Path

RAPL_BASE = Path("/sys/class/powercap")
PREFERRED_DOMAINS = ["package-0", "package-0:dram", "psys"]
def find_rapl_domains():
    candidates = []
    for entry in sorted(RAPL_BASE.glob("intel-rapl:*")):
        name_file = entry / "name"
        energy_file = entry / "energy_uj"
        if name_file.exists() and energy_file.exists():
            with open(name_file) as f:
                name = f.read().strip()
            candidates.append((name, energy_file))
            for sub in sorted(entry.glob("intel-rapl:*:*")):
                sub_name_file = sub / "name"
                sub_energy_file = sub / "energy_uj"
                if sub_name_file.exists() and sub_energy_file.exists():
                    with open(sub_name_file) as f:
                        sub_name = f.read().strip()
                    candidates.append((f"{name}:{sub_name}", sub_energy_file))

    return [(n, p) for n, p in candidates if n in PREFERRED_DOMAINS]


def read_energy(path):
    with open(path) as f:
        return int(f.read().strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, required=True,
                        help="Duration in seconds")
    parser.add_argument("--output", type=str, required=True,
                        help="Output CSV path")
    parser.add_argument("--interval-ms", type=float, default=12.0,
                        help="Polling interval in milliseconds (default 12)")
    args = parser.parse_args()

    domains = find_rapl_domains()
    if not domains:
        print("ERROR: No RAPL domains found at /sys/class/powercap/")
        return 1

    print(f"Sampling {len(domains)} RAPL domains:")
    for name, _ in domains:
        print(f"  - {name}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    interval_s = args.interval_ms / 1000.0
    end_time = time.monotonic() + args.duration

    print(f"\nSampling for {args.duration:.0f}s every {args.interval_ms:.0f}ms")
    print(f"Writing to: {out_path}")

    n_samples = 0
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["monotonic_ns", "wall_ns"] + [f"{name}_uj" for name, _ in domains]
        writer.writerow(header)

        next_tick = time.monotonic()
        while time.monotonic() < end_time:
            mono_ns = time.monotonic_ns()
            wall_ns = time.time_ns()
            energies = [read_energy(p) for _, p in domains]
            writer.writerow([mono_ns, wall_ns] + energies)
            n_samples += 1

            # Sleep until next tick (drift-free scheduling)
            next_tick += interval_s
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)

    print(f"Wrote {n_samples} samples ({n_samples/args.duration:.0f}/s)")
    return 0


if __name__ == "__main__":
    exit(main())