from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


WORDPART_MODES = {
    "e2e_parser",
    "aligned_upper",
    "fixed_part",
    "fixed_part_obj",
    "desc_only",
    "parsed_part_only",
    "parsed_part_color",
    "parsed_part_spatial",
    "parsed_color_spatial",
    "parsed_no_part",
    "parsed_no_color",
    "parsed_no_spatial",
    "parsed_no_desc",
    "full_bundle_mismatch_within",
}
COSMO_MODES = {
    "raw_description",
    "parsed_part",
    "fixed_part",
    "fixed_part_obj",
}


def read_groups(paths: list[Path]) -> dict[tuple[str, str], set[tuple[str, int]]]:
    groups: dict[tuple[str, str], set[tuple[str, int]]] = defaultdict(set)
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                group = (row["model"], row["mode"])
                key = (row["sample"], int(row["part_idx"]))
                if key in groups[group]:
                    raise RuntimeError(f"duplicate key group={group} key={key}")
                value = float(row["iou"])
                if not math.isfinite(value):
                    raise RuntimeError(f"non-finite IoU group={group} key={key}")
                groups[group].add(key)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", required=True)
    args = parser.parse_args()

    result = Path(args.result_dir)
    wordpart_paths = sorted((result / "wordpart").glob("wordpart_rows_shard*.csv"))
    cosmo_paths = sorted((result / "cosmo3d").glob("cosmo_rows_shard*.csv"))
    if len(wordpart_paths) != 6 or len(cosmo_paths) != 6:
        raise RuntimeError(
            f"expected six row shards per model, got WordPart={len(wordpart_paths)} "
            f"CoSMo3D={len(cosmo_paths)}"
        )

    fixed_count = len(list((result / "fixed_prompt_features").glob("*/fixed_prompt_feat.pt")))
    if fixed_count != 1692:
        raise RuntimeError(f"expected 1692 fixed-feature objects, got {fixed_count}")

    groups = read_groups(wordpart_paths + cosmo_paths)
    observed_wp = {mode for model, mode in groups if model == "wordpart_v649e3"}
    observed_cosmo = {mode for model, mode in groups if model == "cosmo3d_v4"}
    if observed_wp != WORDPART_MODES:
        raise RuntimeError(f"WordPart mode mismatch: {sorted(observed_wp)}")
    if observed_cosmo != COSMO_MODES:
        raise RuntimeError(f"CoSMo3D mode mismatch: {sorted(observed_cosmo)}")

    base = groups[("wordpart_v649e3", "e2e_parser")]
    if len(base) != 4271:
        raise RuntimeError(f"expected 4271 target parts, got {len(base)}")
    for group, keys in groups.items():
        if group == ("wordpart_v649e3", "full_bundle_mismatch_within"):
            if not keys < base:
                raise RuntimeError("mismatch keys must be a strict subset of base keys")
            continue
        if keys != base:
            raise RuntimeError(
                f"paired-key mismatch group={group} missing={len(base - keys)} "
                f"extra={len(keys - base)}"
            )

    report = {
        "fixed_feature_objects": fixed_count,
        "target_parts": len(base),
        "wordpart_shards": len(wordpart_paths),
        "cosmo_shards": len(cosmo_paths),
        "wordpart_modes": len(observed_wp),
        "cosmo_modes": len(observed_cosmo),
        "mismatch_targets": len(
            groups[("wordpart_v649e3", "full_bundle_mismatch_within")]
        ),
        "all_non_mismatch_modes_exactly_paired": True,
        "finite_ious": True,
        "integrity_pass": True,
    }
    output = result / "analysis" / "integrity_report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
