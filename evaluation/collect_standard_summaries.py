from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_summary(path: Path) -> dict[str, str]:
    info: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            info[key] = value
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", required=True)
    parser.add_argument("--out_csv", default="all_summary.csv")
    args = parser.parse_args()

    base = Path(args.base_dir)
    rows = []
    for summary in sorted(base.glob("**/summary.txt")):
        info = read_summary(summary)
        rows.append(
            {
                "relative_dir": str(summary.parent.relative_to(base)),
                "benchmark": info.get("benchmark", ""),
                "datatype": info.get("d3com_datatype", ""),
                "pose": info.get("pose", ""),
                "prompt": info.get("prompt", ""),
                "samples": info.get("samples", ""),
                "average_miou": info.get("average_miou", ""),
                "elapsed_sec": info.get("elapsed_sec", ""),
            }
        )

    out_path = base / args.out_csv
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "relative_dir",
            "benchmark",
            "datatype",
            "pose",
            "prompt",
            "samples",
            "average_miou",
            "elapsed_sec",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(out_path)
    for row in rows:
        print(
            f"{row['relative_dir']}: {row['benchmark']} {row['datatype']} "
            f"{row['pose']} {row['prompt']} n={row['samples']} "
            f"mIoU={row['average_miou']} sec={row['elapsed_sec']}"
        )


if __name__ == "__main__":
    main()
