from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


MODE_ROWS = (
    ("Deployment", "Parsed description", "e2e_parser"),
    (
        "Upper bound",
        "Aligned part+color, parsed spatial",
        "aligned_pc_parsed_spatial",
    ),
    ("Factor availability", "Description only", "desc_only"),
    ("Factor availability", "Part + color", "part_color"),
    ("Factor availability", "Part + spatial", "part_spatial"),
    ("Factor availability", "Spatial only", "spatial_only"),
    ("Language control", "Within-object mismatch", "desc_mismatch_within"),
    ("Language control", "Global same-cardinality mismatch", "desc_mismatch_global"),
)

COMPARISONS = (
    (
        "parser_cost",
        "e2e_parser",
        "aligned_pc_parsed_spatial",
        "parsed_description_minus_aligned_upper_bound",
    ),
    (
        "within_object_mismatch",
        "desc_mismatch_within",
        "desc_only",
        "within_object_mismatch_minus_correct_description",
    ),
    (
        "global_mismatch",
        "desc_mismatch_global",
        "desc_only",
        "global_mismatch_minus_correct_description",
    ),
)


def read_rows(full_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(full_dir.glob("per_part_rows_shard*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"no per-part rows found under {full_dir}")
    return rows


def finite(values):
    array = np.asarray(values, dtype=np.float64)
    return array[np.isfinite(array)]


def summarize(rows: list[dict]) -> list[dict]:
    output = []
    for mode in sorted({row["mode"] for row in rows}):
        values = finite([float(row["iou"]) for row in rows if row["mode"] == mode])
        output.append(
            {
                "mode": mode,
                "n": int(values.size),
                "mean_iou": float(values.mean()),
                "median_iou": float(np.median(values)),
            }
        )
    return output


def index_mode(rows: list[dict], mode: str) -> dict[tuple[str, int], float]:
    output = {}
    for row in rows:
        if row["mode"] != mode:
            continue
        value = float(row["iou"])
        if np.isfinite(value):
            output[(row["sample"], int(row["part_idx"]))] = value
    return output


def bootstrap_mean_delta(
    delta: np.ndarray,
    seed: int,
    iterations: int,
    chunk_size: int = 256,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    estimates = []
    remaining = iterations
    while remaining > 0:
        current = min(chunk_size, remaining)
        indices = rng.integers(0, delta.size, size=(current, delta.size))
        estimates.append(delta[indices].mean(axis=1))
        remaining -= current
    distribution = np.concatenate(estimates)
    return tuple(float(value) for value in np.quantile(distribution, [0.025, 0.975]))


def paired_comparisons(
    rows: list[dict], seed: int, iterations: int
) -> list[dict]:
    output = []
    for offset, (name, candidate_mode, reference_mode, label) in enumerate(COMPARISONS):
        candidate = index_mode(rows, candidate_mode)
        reference = index_mode(rows, reference_mode)
        keys = sorted(set(candidate) & set(reference))
        delta = np.asarray(
            [candidate[key] - reference[key] for key in keys], dtype=np.float64
        )
        low, high = bootstrap_mean_delta(delta, seed + offset, iterations)
        output.append(
            {
                "comparison": name,
                "label": label,
                "candidate_mode": candidate_mode,
                "reference_mode": reference_mode,
                "n": len(keys),
                "candidate_mean": float(np.mean([candidate[key] for key in keys])),
                "reference_mean": float(np.mean([reference[key] for key in keys])),
                "mean_delta": float(delta.mean()),
                "ci95_low": low,
                "ci95_high": high,
            }
        )
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--bootstrap_iterations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20260716)
    args = parser.parse_args()

    full_dir = Path(args.full_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(full_dir)
    summary = summarize(rows)
    by_mode = {row["mode"]: row for row in summary}

    main_rows = []
    for group, label, mode in MODE_ROWS:
        row = by_mode[mode]
        main_rows.append(
            {
                "group": group,
                "condition": label,
                "mode": mode,
                "n": row["n"],
                "mean_iou": row["mean_iou"],
                "median_iou": row["median_iou"],
            }
        )

    comparisons = paired_comparisons(rows, args.seed, args.bootstrap_iterations)
    write_csv(output_dir / "open_description_summary.csv", summary)
    write_csv(output_dir / "open_description_main_rows.csv", main_rows)
    write_csv(output_dir / "open_description_paired_controls.csv", comparisons)
    (output_dir / "open_description_results.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "main_rows": main_rows,
                "paired_controls": comparisons,
                "bootstrap_iterations": args.bootstrap_iterations,
                "seed": args.seed,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"main_rows": main_rows, "paired_controls": comparisons}, indent=2))


if __name__ == "__main__":
    main()
