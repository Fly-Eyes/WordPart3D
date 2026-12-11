from __future__ import annotations

import argparse
import csv
import html
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


ORDER = (
    "factor_sum",
    "factorized_fusion",
    "factor_dropout",
    "partial_query",
    "full_wordpart",
)


def load_variant(path: Path, expected_mode: str) -> dict[tuple[str, int], float]:
    values: dict[tuple[str, int], float] = {}
    for csv_path in sorted(path.glob("wordpart_rows_shard*.csv")):
        with csv_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["mode"] != expected_mode:
                    continue
                key = (row["sample"], int(row["part_idx"]))
                if key in values:
                    raise RuntimeError(f"duplicate target key {key} in {path}")
                value = float(row["iou"])
                if not np.isfinite(value):
                    raise RuntimeError(f"non-finite value for {key} in {path}")
                values[key] = value
    return values


def object_values(targets: dict[tuple[str, int], float], objects: list[str]) -> np.ndarray:
    grouped: dict[str, list[float]] = defaultdict(list)
    for (sample, _), value in targets.items():
        grouped[sample].append(value)
    return np.array([np.mean(grouped[sample]) for sample in objects], dtype=np.float64)


def interval(
    current: np.ndarray,
    previous: np.ndarray,
    iterations: int,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    diff = current - previous
    draws = np.empty(iterations, dtype=np.float64)
    count = len(diff)
    for start in range(0, iterations, 500):
        stop = min(iterations, start + 500)
        indices = rng.integers(0, count, size=(stop - start, count))
        draws[start:stop] = diff[indices].mean(axis=1)
    return float(diff.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_root", required=True)
    parser.add_argument("--full_rows", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--bootstrap_iterations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260716)
    args = parser.parse_args()

    root = Path(args.eval_root)
    sources = {
        "factor_sum": (root / "factor_sum", "simple_factor_sum"),
        "factorized_fusion": (root / "factorized_fusion", "e2e_parser"),
        "factor_dropout": (root / "factor_dropout", "e2e_parser"),
        "partial_query": (root / "partial_query", "e2e_parser"),
        "full_wordpart": (Path(args.full_rows), "e2e_parser"),
    }
    target_values = {name: load_variant(path, mode) for name, (path, mode) in sources.items()}
    reference = set(target_values["full_wordpart"])
    if len(reference) != 4271:
        raise RuntimeError(f"expected 4271 full target keys, got {len(reference)}")
    for name in ORDER:
        if set(target_values[name]) != reference:
            raise RuntimeError(f"target-key mismatch for {name}: {len(target_values[name])}")
    objects = sorted({sample for sample, _ in reference})
    if len(objects) != 1692:
        raise RuntimeError(f"expected 1692 objects, got {len(objects)}")

    arrays = {name: object_values(target_values[name], objects) for name in ORDER}
    summary = []
    flags = {
        "factor_sum": (0, 0, 0, 0),
        "factorized_fusion": (1, 0, 0, 0),
        "factor_dropout": (1, 1, 0, 0),
        "partial_query": (1, 1, 1, 0),
        "full_wordpart": (1, 1, 1, 1),
    }
    for name in ORDER:
        fusion, dropout, partial, mask = flags[name]
        summary.append(
            {
                "variant": name,
                "factorized_fusion": fusion,
                "factor_dropout": dropout,
                "partial_query_supervision": partial,
                "direct_mask_supervision": mask,
                "target_count": 4271,
                "object_count": 1692,
                "open_description_miou": float(arrays[name].mean()),
            }
        )

    rng = np.random.default_rng(args.seed)
    comparisons = []
    for previous, current in zip(ORDER, ORDER[1:]):
        delta, low, high = interval(arrays[current], arrays[previous], args.bootstrap_iterations, rng)
        comparisons.append(
            {
                "comparison": f"{current}-minus-{previous}",
                "delta": delta,
                "ci_low": low,
                "ci_high": high,
                "bootstrap_iterations": args.bootstrap_iterations,
                "bootstrap_unit": "object",
            }
        )

    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "structural_ablation_summary.csv", summary)
    write_csv(output / "structural_ablation_paired_comparisons.csv", comparisons)
    verdict = {
        "status": "complete",
        "metric": "equal-object sample-average mIoU",
        "target_count": 4271,
        "object_count": 1692,
        "summary": summary,
        "comparisons": comparisons,
    }
    (output / "structural_ablation_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")

    rows_html = "".join(
        f"<tr><td>{html.escape(row['variant'])}</td><td>{row['factorized_fusion']}</td>"
        f"<td>{row['factor_dropout']}</td><td>{row['partial_query_supervision']}</td>"
        f"<td>{row['direct_mask_supervision']}</td><td>{100*row['open_description_miou']:.2f}</td></tr>"
        for row in summary
    )
    comp_html = "".join(
        f"<tr><td>{html.escape(row['comparison'])}</td><td>{100*row['delta']:.2f}</td>"
        f"<td>[{100*row['ci_low']:.2f}, {100*row['ci_high']:.2f}]</td></tr>"
        for row in comparisons
    )
    report = f"""<!doctype html><meta charset=\"utf-8\"><title>WordPart structural ablation</title>
<style>body{{font-family:Arial,sans-serif;max-width:1000px;margin:32px auto;color:#202124}}table{{border-collapse:collapse;width:100%;margin:16px 0}}th,td{{border:1px solid #ccd0d5;padding:8px}}th{{background:#f3f4f6}}</style>
<h1>WordPart v6.49 matched structural ablation</h1>
<table><tr><th>Variant</th><th>Fusion</th><th>Dropout</th><th>Partial query</th><th>Direct mask</th><th>mIoU (%)</th></tr>{rows_html}</table>
<h2>Cumulative paired effects</h2><table><tr><th>Comparison</th><th>Delta</th><th>95% CI</th></tr>{comp_html}</table>"""
    (output / "structural_ablation_report.html").write_text(report, encoding="utf-8")
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
