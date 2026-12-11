from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SETTING_MAP = {
    ("3DCompat-Coarse", "Canonical", "{Part} of {Obj.}"): "3dcoarse_canon_decor",
    ("3DCompat-Coarse", "Canonical", "{Part}"): "3dcoarse_canon_plain",
    ("3DCompat-Coarse", "Rotated", "{Part} of {Obj.}"): "3dcoarse_rot_decor",
    ("3DCompat-Coarse", "Rotated", "{Part}"): "3dcoarse_rot_plain",
    ("3DCompat-Fine", "Canonical", "{Part} of {Obj.}"): "3dfine_canon_decor",
    ("3DCompat-Fine", "Canonical", "{Part}"): "3dfine_canon_plain",
    ("3DCompat-Fine", "Rotated", "{Part} of {Obj.}"): "3dfine_rot_decor",
    ("3DCompat-Fine", "Rotated", "{Part}"): "3dfine_rot_plain",
    ("ShapeNet-Part", "Canonical", "{Part} of {Obj.}"): "shapenet_canon_decor",
    ("ShapeNet-Part", "Canonical", "{Part}"): "shapenet_canon_plain",
    ("ShapeNet-Part", "Rotated", "{Part} of {Obj.}"): "shapenet_rot_decor",
    ("ShapeNet-Part", "Rotated", "{Part}"): "shapenet_rot_plain",
    ("PartNet-E", "Canonical", "{Part} of {Obj.}"): "partnet_canon_decor",
    ("PartNet-E", "Canonical", "{Part}"): "partnet_canon_plain",
    ("PartNet-E", "Rotated", "{Part} of {Obj.}"): "partnet_rot_decor",
    ("PartNet-E", "Rotated", "{Part}"): "partnet_rot_plain",
}


def read_csv(path: str) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wordpart_audit", required=True)
    parser.add_argument("--cosmo_summary", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--out_json", required=True)
    args = parser.parse_args()

    wordpart = {
        row["setting"]: float(row["category_macro_object_miou"])
        for row in read_csv(args.wordpart_audit)
    }
    output = []
    for row in read_csv(args.cosmo_summary):
        if row["checkpoint"] != "v4 ckpt_200":
            continue
        key = (row["dataset"], row["pose"], row["prompt"])
        setting = SETTING_MAP[key]
        wordpart_value = wordpart[setting] * 100.0
        cosmo_value = float(row["local_mIoU_percent"])
        output.append(
            {
                "setting": setting,
                "dataset": row["dataset"],
                "pose": row["pose"],
                "prompt": row["prompt"],
                "metric": "category-macro object mIoU (%)",
                "wordpart_v649e3": wordpart_value,
                "cosmo3d_v4": cosmo_value,
                "wordpart_minus_cosmo": wordpart_value - cosmo_value,
                "wordpart_wins": int(wordpart_value > cosmo_value),
            }
        )

    if len(output) != 16 or set(wordpart) != {row["setting"] for row in output}:
        raise RuntimeError("standard benchmark mapping is incomplete")
    output.sort(key=lambda row: row["setting"])
    out_csv = Path(args.out_csv)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    verdict = {
        "metric": "category-macro object mIoU (%)",
        "settings": len(output),
        "wordpart_wins": sum(row["wordpart_wins"] for row in output),
        "minimum_delta": min(row["wordpart_minus_cosmo"] for row in output),
        "maximum_delta": max(row["wordpart_minus_cosmo"] for row in output),
        "rows": output,
    }
    Path(args.out_json).write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
