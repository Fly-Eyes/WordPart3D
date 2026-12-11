from __future__ import annotations

import argparse
import csv
import html
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


MODES = (
    "aligned_full",
    "aligned_no_part",
    "aligned_no_color",
    "aligned_no_spatial",
    "aligned_no_desc",
    "aligned_part_only",
    "aligned_color_only",
    "aligned_spatial_only",
    "aligned_desc_only",
)


def read_rows(input_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(input_dir.glob("wordpart_rows_shard*.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            rows.extend(csv.DictReader(handle))
    return [row for row in rows if row["mode"] in MODES]


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_interval(
    full: np.ndarray,
    other: np.ndarray,
    iterations: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    diff = full - other
    draws = np.empty(iterations, dtype=np.float64)
    count = len(diff)
    for start in range(0, iterations, 500):
        stop = min(iterations, start + 500)
        indices = rng.integers(0, count, size=(stop - start, count))
        draws[start:stop] = diff[indices].mean(axis=1)
    return float(diff.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--bootstrap_iterations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260716)
    args = parser.parse_args()

    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = read_rows(Path(args.input_dir))
    if not rows:
        raise RuntimeError("no semantic-factor rows found")

    by_mode_key: dict[str, dict[tuple[str, int], float]] = defaultdict(dict)
    by_mode_object: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        mode = row["mode"]
        key = (row["sample"], int(row["part_idx"]))
        if key in by_mode_key[mode]:
            raise RuntimeError(f"duplicate key for {mode}: {key}")
        value = float(row["iou"])
        if not np.isfinite(value):
            raise RuntimeError(f"non-finite IoU for {mode}: {key}")
        by_mode_key[mode][key] = value
        by_mode_object[mode][row["sample"]].append(value)

    missing_modes = sorted(set(MODES) - set(by_mode_key))
    if missing_modes:
        raise RuntimeError(f"missing modes: {missing_modes}")
    reference_keys = set(by_mode_key["aligned_full"])
    if len(reference_keys) != 4271:
        raise RuntimeError(f"expected 4271 target keys, got {len(reference_keys)}")
    for mode in MODES:
        if set(by_mode_key[mode]) != reference_keys:
            raise RuntimeError(f"target-key mismatch for {mode}")

    objects = sorted(by_mode_object["aligned_full"])
    if len(objects) != 1692:
        raise RuntimeError(f"expected 1692 objects, got {len(objects)}")
    object_values: dict[str, np.ndarray] = {}
    summary: list[dict] = []
    for mode in MODES:
        values = np.array([np.mean(by_mode_object[mode][sample]) for sample in objects])
        object_values[mode] = values
        summary.append(
            {
                "mode": mode,
                "target_count": len(by_mode_key[mode]),
                "object_count": len(values),
                "sample_average_miou": float(values.mean()),
                "provisional_spatial": 1,
            }
        )

    rng = np.random.default_rng(args.seed)
    comparisons: list[dict] = []
    for mode in MODES[1:]:
        delta, low, high = paired_interval(
            object_values["aligned_full"],
            object_values[mode],
            args.bootstrap_iterations,
            rng,
        )
        comparisons.append(
            {
                "comparison": f"aligned_full-minus-{mode}",
                "delta": delta,
                "ci_low": low,
                "ci_high": high,
                "bootstrap_iterations": args.bootstrap_iterations,
                "bootstrap_unit": "object",
            }
        )

    write_csv(output / "semantic_factor_summary.csv", summary)
    write_csv(output / "semantic_factor_paired_comparisons.csv", comparisons)
    verdict = {
        "status": "complete",
        "metric": "equal-object sample-average mIoU",
        "target_count": 4271,
        "object_count": 1692,
        "bootstrap_iterations": args.bootstrap_iterations,
        "seed": args.seed,
        "provisional_spatial": True,
        "spatial_source": "Qwen-normalized spatial phrase in aligned feature root",
        "summary": summary,
        "comparisons": comparisons,
    }
    (output / "semantic_factor_verdict.json").write_text(
        json.dumps(verdict, indent=2), encoding="utf-8"
    )

    summary_rows = "".join(
        f"<tr><td>{html.escape(row['mode'])}</td><td>{100 * row['sample_average_miou']:.2f}</td></tr>"
        for row in summary
    )
    comparison_rows = "".join(
        f"<tr><td>{html.escape(row['comparison'])}</td><td>{100 * row['delta']:.2f}</td>"
        f"<td>[{100 * row['ci_low']:.2f}, {100 * row['ci_high']:.2f}]</td></tr>"
        for row in comparisons
    )
    report = f"""<!doctype html><meta charset=\"utf-8\"><title>WordPart semantic-factor ablation</title>
<style>body{{font-family:Arial,sans-serif;max-width:960px;margin:32px auto;color:#202124}}table{{border-collapse:collapse;width:100%;margin:16px 0}}th,td{{border:1px solid #ccd0d5;padding:8px;text-align:left}}th{{background:#f3f4f6}}.note{{border-left:4px solid #b45309;padding:10px 14px;background:#fff7ed}}</style>
<h1>WordPart v6.49 semantic-factor ablation</h1>
<p class=\"note\"><strong>Preliminary spatial input:</strong> the spatial factor uses the current Qwen-normalized phrase feature. Part and color are generation-aligned. This report must be replaced when generation-time spatial labels are available.</p>
<h2>Sample-average mIoU</h2><table><tr><th>Mode</th><th>mIoU (%)</th></tr>{summary_rows}</table>
<h2>Paired full-minus-ablation comparisons</h2><table><tr><th>Comparison</th><th>Delta (points)</th><th>95% CI</th></tr>{comparison_rows}</table>
"""
    (output / "semantic_factor_report.html").write_text(report, encoding="utf-8")
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
