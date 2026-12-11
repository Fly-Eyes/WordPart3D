from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


FIELDNAMES = ["benchmark", "d3com_datatype", "pose", "prompt", "category", "sample_index", "miou"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--setting_dir", required=True)
    parser.add_argument("--num_shards", type=int, required=True)
    args = parser.parse_args()

    setting_dir = Path(args.setting_dir)
    rows: list[dict[str, str]] = []
    for shard_id in range(args.num_shards):
        shard_csv = setting_dir / f"shard_{shard_id}" / "per_sample.csv"
        if not shard_csv.exists():
            raise FileNotFoundError(shard_csv)
        with shard_csv.open("r", encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))

    rows.sort(key=lambda r: (r["category"], int(r["sample_index"])))
    with (setting_dir / "per_sample.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    by_cat: dict[str, list[float]] = {}
    for row in rows:
        by_cat.setdefault(row["category"], []).append(float(row["miou"]))

    summary_rows = []
    for category in sorted(by_cat):
        vals = by_cat[category]
        summary_rows.append({"category": category, "n": len(vals), "mean_miou": float(np.mean(vals))})
    all_vals = [float(row["miou"]) for row in rows]
    summary_rows.append({"category": "Average", "n": len(all_vals), "mean_miou": float(np.mean(all_vals)) if all_vals else 0.0})

    with (setting_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["category", "n", "mean_miou"])
        writer.writeheader()
        writer.writerows(summary_rows)

    first = rows[0] if rows else {}
    avg = float(np.mean(all_vals)) if all_vals else 0.0
    (setting_dir / "summary.txt").write_text(
        f"benchmark={first.get('benchmark', '')}\n"
        f"d3com_datatype={first.get('d3com_datatype', '')}\n"
        f"pose={first.get('pose', '')}\n"
        f"prompt={first.get('prompt', '')}\n"
        f"samples={len(all_vals)}\n"
        f"average_miou={avg:.6f}\n",
        encoding="utf-8",
    )
    print(f"{setting_dir} average_miou={avg:.6f} samples={len(all_vals)}")


if __name__ == "__main__":
    main()
