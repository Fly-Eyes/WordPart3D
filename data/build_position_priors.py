#!/usr/bin/env python3
"""Build training-only position priors for WordPart parser-chain inference."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

SMALL_LARGE = {"small", "large"}
EPS = 1e-8


def clean_part(text: str) -> str:
    return str(text).strip().lower()


def split_position_desc(pos_desc: str) -> tuple[str, str | None]:
    tokens = str(pos_desc).strip().lower().split()
    size_label = None
    kept = []
    for tok in tokens:
        if tok in SMALL_LARGE:
            size_label = tok
        else:
            kept.append(tok)
    direction = " ".join(kept) if kept else "central"
    return direction, size_label


def median_or_none(rows: list[np.ndarray]) -> list[float] | None:
    if not rows:
        return None
    return np.median(np.stack(rows, axis=0), axis=0).astype(float).tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_root", required=True)
    ap.add_argument("--train_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--min_count", type=int, default=1)
    args = ap.parse_args()

    labels_root = Path(args.labels_root)
    train_root = Path(args.train_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    center_by_direction: dict[str, list[np.ndarray]] = defaultdict(list)
    size_by_cat_part_size: dict[str, list[np.ndarray]] = defaultdict(list)
    size_by_cat_part: dict[str, list[np.ndarray]] = defaultdict(list)
    raw_pos_counter: Counter[str] = Counter()
    direction_counter: Counter[str] = Counter()
    size_counter: Counter[str] = Counter()
    failures = []

    for npz_path in tqdm(sorted(labels_root.glob("*.npz")), desc="position priors"):
        sample = npz_path.stem
        points_path = train_root / sample / "points.pt"
        try:
            labels = np.load(npz_path, allow_pickle=True)
            pts = torch.load(points_path, map_location="cpu", weights_only=False).numpy()
            obj_min = pts.min(axis=0).astype(np.float64)
            obj_max = pts.max(axis=0).astype(np.float64)
            obj_size = obj_max - obj_min
            category = str(labels["category"][0]).strip().lower()
            parts = [clean_part(x) for x in labels["parts"]]
            pos_labels = labels["pos_labels"].astype(np.float64)
            pos_descs = [str(x).strip().lower() for x in labels["pos_descs"]]
            for part, pos_6d, pos_desc in zip(parts, pos_labels, pos_descs):
                raw_pos_counter[pos_desc] += 1
                direction, size_label = split_position_desc(pos_desc)
                direction_counter[direction] += 1
                if size_label:
                    size_counter[size_label] += 1
                center = pos_6d[:3]
                size = pos_6d[3:]
                center_ratio = (center - obj_min) / (obj_size + EPS)
                size_ratio = size / (obj_size + EPS)
                center_by_direction[direction].append(center_ratio)
                key_cp = f"{category}|||{part}"
                size_by_cat_part[key_cp].append(size_ratio)
                if size_label:
                    key_cps = f"{category}|||{part}|||{size_label}"
                    size_by_cat_part_size[key_cps].append(size_ratio)
        except Exception as exc:
            failures.append({"sample": sample, "error": repr(exc)})

    direction_priors = {}
    for direction, rows in sorted(center_by_direction.items()):
        if len(rows) >= args.min_count:
            direction_priors[direction] = {
                "count": len(rows),
                "center_ratio_median": median_or_none(rows),
                "center_ratio_mean": np.mean(np.stack(rows, axis=0), axis=0).astype(float).tolist(),
            }

    size_priors_cat_part = {}
    for key, rows in sorted(size_by_cat_part.items()):
        if len(rows) >= args.min_count:
            category, part = key.split("|||")
            size_priors_cat_part[key] = {
                "category": category,
                "part": part,
                "count": len(rows),
                "size_ratio_median": median_or_none(rows),
                "size_ratio_mean": np.mean(np.stack(rows, axis=0), axis=0).astype(float).tolist(),
            }

    size_priors_cat_part_size = {}
    for key, rows in sorted(size_by_cat_part_size.items()):
        if len(rows) >= args.min_count:
            category, part, size_label = key.split("|||")
            size_priors_cat_part_size[key] = {
                "category": category,
                "part": part,
                "size_label": size_label,
                "count": len(rows),
                "size_ratio_median": median_or_none(rows),
                "size_ratio_mean": np.mean(np.stack(rows, axis=0), axis=0).astype(float).tolist(),
            }

    priors = {
        "source": {
            "labels_root": str(labels_root),
            "train_root": str(train_root),
            "note": "training set only; eval/test labels are not used",
        },
        "direction_labels": sorted(direction_priors),
        "direction_priors": direction_priors,
        "size_priors_category_part_size": size_priors_cat_part_size,
        "size_priors_category_part": size_priors_cat_part,
        "raw_pos_desc_counts": dict(raw_pos_counter.most_common()),
        "direction_counts": dict(direction_counter.most_common()),
        "size_label_counts": dict(size_counter.most_common()),
        "failures": failures[:200],
        "num_failures": len(failures),
    }

    (out_dir / "position_priors.json").write_text(
        json.dumps(priors, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    labels_arr = np.array(sorted(direction_priors))
    centers = np.stack([direction_priors[x]["center_ratio_median"] for x in labels_arr]).astype(np.float32)
    np.savez_compressed(out_dir / "position_direction_priors.npz", labels=labels_arr, center_ratio=centers)

    summary = {
        "num_direction_labels": len(direction_priors),
        "num_size_category_part": len(size_priors_cat_part),
        "num_size_category_part_size": len(size_priors_cat_part_size),
        "top_direction_counts": dict(direction_counter.most_common(30)),
        "size_label_counts": dict(size_counter.most_common()),
        "num_failures": len(failures),
    }
    (out_dir / "position_priors_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
