from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


ROOT = Path(os.environ.get("WORDPART_ROOT", Path(__file__).resolve().parents[1]))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wordpart_paths import D3COMPAT_ROOT, ensure_project_paths

ensure_project_paths()
from app.segment._data import prep_points_val3d
from model.network import PromptPart3DNetwork


MODES = (
    "e2e_parser",
    "aligned_pc_parsed_spatial",
    "spatial_zero",
    "desc_zero",
    "desc_spatial",
    "desc_only",
    "part_color",
    "part_only",
    "color_only",
    "color_spatial",
    "part_spatial",
    "spatial_only",
    "desc_mismatch_within",
    "desc_mismatch_global",
)


def norm_state(state):
    if isinstance(state, dict):
        state = state.get("model_state_dict", state.get("state_dict", state))
    if all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    return state


def load_model(ckpt: str, fusion_mode: str, device: torch.device):
    model = PromptPart3DNetwork(args=SimpleNamespace(fusion_mode=fusion_mode))
    missing, unexpected = model.load_state_dict(
        norm_state(torch.load(ckpt, map_location="cpu", weights_only=False)),
        strict=False,
    )
    print(
        "loaded",
        ckpt,
        "missing",
        len(missing),
        "unexpected",
        len(unexpected),
        flush=True,
    )
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint mismatch: missing={missing[:10]} unexpected={unexpected[:10]}"
        )
    return model.to(device).eval()


def masks_to_gt(mask: np.ndarray) -> np.ndarray:
    mask_bool = mask.astype(bool)
    active = mask_bool.sum(axis=0)
    gt = np.zeros(mask.shape[1], dtype=np.int64)
    for index in range(mask.shape[0]):
        gt[np.logical_and(mask_bool[index], active == 1)] = index + 1
    return gt


def sample_path(sample: str):
    for category in sorted(os.listdir(D3COMPAT_ROOT)):
        path = Path(D3COMPAT_ROOT) / category / sample
        if path.exists():
            return category, path
    raise FileNotFoundError(sample)


def stable_sample_seed(sample: str, base_seed: int) -> int:
    digest = hashlib.sha256(sample.encode("utf-8")).digest()
    return (int.from_bytes(digest[:4], "little") ^ base_seed) % (2**32)


def set_sample_seed(sample: str, base_seed: int) -> None:
    seed = stable_sample_seed(sample, base_seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def assert_prompt_alignment(sample: str, aligned: dict, parsed: dict) -> None:
    if aligned["desc_feats"].shape != parsed["desc_feats"].shape:
        raise RuntimeError(f"description shape mismatch for {sample}")
    if len(aligned["meta"]) != len(parsed["meta"]):
        raise RuntimeError(f"metadata length mismatch for {sample}")
    fields = ("part_idx", "chosen_slot_index", "sent", "combo")
    for row_index, (left, right) in enumerate(zip(aligned["meta"], parsed["meta"])):
        for field in fields:
            if left.get(field) != right.get(field):
                raise RuntimeError(
                    f"feature alignment mismatch sample={sample} row={row_index} "
                    f"field={field}: {left.get(field)!r} != {right.get(field)!r}"
                )


def load_sample(
    sample: str,
    aligned_root: Path,
    parsed_root: Path,
    base_seed: int,
):
    set_sample_seed(sample, base_seed)
    category, base = sample_path(sample)
    points = torch.load(base / "points.pt", map_location="cpu", weights_only=False).numpy()
    rgb = torch.load(base / "rgb.pt", map_location="cpu", weights_only=False).numpy()
    normals = torch.load(base / "normals.pt", map_location="cpu", weights_only=False).numpy()
    mask = torch.load(base / "mask2points.pt", map_location="cpu", weights_only=False).numpy()
    with open(base / "mask_labels.txt", encoding="utf-8") as handle:
        parts = [line.strip() for line in handle if line.strip()]

    aligned = torch.load(
        aligned_root / sample / "prompt_feat.pt",
        map_location="cpu",
        weights_only=False,
    )
    parsed = torch.load(
        parsed_root / sample / "prompt_feat.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert_prompt_alignment(sample, aligned, parsed)
    required_spatial = ("spatial_text_feats", "spatial_has_mask", "spatial_type_ids")
    if not all(key in aligned for key in required_spatial):
        raise KeyError(f"normalized spatial fields missing for {sample}")

    gt = masks_to_gt(mask)
    point_data = prep_points_val3d(
        points,
        rgb * 255.0,
        normals,
        gt.copy(),
        points,
        torch.from_numpy(gt).long(),
    )
    point_data["xyz_visualization"] = torch.from_numpy(points).float()
    return {
        "sample": sample,
        "category": category,
        "parts": parts,
        "gt_full": gt,
        "point_data": point_data,
        "aligned": aligned,
        "parsed": parsed,
    }


def move_data(data: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor) and "full" not in key and key != "xyz_visualization":
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def same_cardinality_mapping(samples: list[str], aligned_root: Path) -> dict[str, str]:
    by_count: dict[int, list[str]] = {}
    for sample in samples:
        prompt = torch.load(
            aligned_root / sample / "prompt_feat.pt",
            map_location="cpu",
            weights_only=False,
        )
        count = int(prompt["desc_feats"].shape[0])
        by_count.setdefault(count, []).append(sample)

    mapping = {}
    for count, group in sorted(by_count.items()):
        group = sorted(group)
        if len(group) < 2:
            raise RuntimeError(f"no valid global mismatch for part count {count}")
        shifted = group[1:] + group[:1]
        mapping.update(zip(group, shifted))
    return mapping


def within_object_derangement(sentences: list[str]) -> tuple[int, ...] | None:
    indices = tuple(range(len(sentences)))
    if len(indices) < 2:
        return None
    for permutation in itertools.permutations(indices):
        if all(
            permutation[index] != index
            and sentences[permutation[index]] != sentences[index]
            for index in indices
        ):
            return permutation
    return None


def build_data(
    obj: dict,
    device: torch.device,
    mode: str,
    aligned_root: Path,
    global_map: dict[str, str],
):
    data = move_data(dict(obj["point_data"]), device)
    aligned = obj["aligned"]
    parsed = obj["parsed"]
    count = int(aligned["label_embeds"].shape[0])

    aligned_part = aligned["label_embeds"][:, 0, :]
    parsed_part = parsed["label_embeds"][:, 0, :]
    aligned_color = aligned["color_labels"][:, 0, :]
    parsed_color = parsed["color_labels"][:, 0, :]
    description = aligned["desc_feats"][:, 0, :]
    spatial = aligned["spatial_text_feats"][:, 0, :]
    spatial_mask = aligned["spatial_has_mask"][:, 0]
    spatial_type = aligned["spatial_type_ids"][:, 0]

    zero_part = torch.zeros_like(aligned_part)
    zero_color = torch.zeros_like(aligned_color)
    zero_description = torch.zeros_like(description)
    zero_position = torch.zeros_like(aligned["pos_labels"][:, 0, :])
    zero_spatial = torch.zeros_like(spatial)
    zero_spatial_mask = torch.zeros_like(spatial_mask)
    no_spatial_type = torch.full_like(spatial_type, 2)

    control_source = ""
    input_sentences = [str(meta.get("sent", "")) for meta in aligned["meta"]]
    if mode == "e2e_parser":
        use_part, use_color, use_description = parsed_part, parsed_color, description
        use_spatial, use_spatial_mask, use_spatial_type = spatial, spatial_mask, spatial_type
    elif mode == "aligned_pc_parsed_spatial":
        use_part, use_color, use_description = aligned_part, aligned_color, description
        use_spatial, use_spatial_mask, use_spatial_type = spatial, spatial_mask, spatial_type
    elif mode == "spatial_zero":
        use_part, use_color, use_description = aligned_part, aligned_color, description
        use_spatial, use_spatial_mask, use_spatial_type = (
            zero_spatial,
            zero_spatial_mask,
            no_spatial_type,
        )
    elif mode == "desc_zero":
        use_part, use_color, use_description = aligned_part, aligned_color, zero_description
        use_spatial, use_spatial_mask, use_spatial_type = spatial, spatial_mask, spatial_type
    elif mode == "desc_spatial":
        use_part, use_color, use_description = zero_part, zero_color, description
        use_spatial, use_spatial_mask, use_spatial_type = spatial, spatial_mask, spatial_type
    elif mode == "desc_only":
        use_part, use_color, use_description = zero_part, zero_color, description
        use_spatial, use_spatial_mask, use_spatial_type = (
            zero_spatial,
            zero_spatial_mask,
            no_spatial_type,
        )
    elif mode == "part_color":
        use_part, use_color, use_description = aligned_part, aligned_color, zero_description
        use_spatial, use_spatial_mask, use_spatial_type = (
            zero_spatial,
            zero_spatial_mask,
            no_spatial_type,
        )
    elif mode == "part_only":
        use_part, use_color, use_description = aligned_part, zero_color, zero_description
        use_spatial, use_spatial_mask, use_spatial_type = (
            zero_spatial,
            zero_spatial_mask,
            no_spatial_type,
        )
    elif mode == "color_only":
        use_part, use_color, use_description = zero_part, aligned_color, zero_description
        use_spatial, use_spatial_mask, use_spatial_type = (
            zero_spatial,
            zero_spatial_mask,
            no_spatial_type,
        )
    elif mode == "color_spatial":
        use_part, use_color, use_description = zero_part, aligned_color, zero_description
        use_spatial, use_spatial_mask, use_spatial_type = spatial, spatial_mask, spatial_type
    elif mode == "part_spatial":
        use_part, use_color, use_description = aligned_part, zero_color, zero_description
        use_spatial, use_spatial_mask, use_spatial_type = spatial, spatial_mask, spatial_type
    elif mode == "spatial_only":
        use_part, use_color, use_description = zero_part, zero_color, zero_description
        use_spatial, use_spatial_mask, use_spatial_type = spatial, spatial_mask, spatial_type
    elif mode == "desc_mismatch_within":
        permutation = within_object_derangement(input_sentences)
        if permutation is None:
            return None
        use_part, use_color = zero_part, zero_color
        use_description = description[list(permutation)]
        input_sentences = [input_sentences[index] for index in permutation]
        use_spatial, use_spatial_mask, use_spatial_type = (
            zero_spatial,
            zero_spatial_mask,
            no_spatial_type,
        )
        control_source = "within_object_derangement"
    elif mode == "desc_mismatch_global":
        source_sample = global_map[obj["sample"]]
        source_prompt = torch.load(
            aligned_root / source_sample / "prompt_feat.pt",
            map_location="cpu",
            weights_only=False,
        )
        if int(source_prompt["desc_feats"].shape[0]) != count:
            raise RuntimeError(f"global mismatch count mismatch for {obj['sample']}")
        use_part, use_color = zero_part, zero_color
        use_description = source_prompt["desc_feats"][:, 0, :]
        input_sentences = [str(meta.get("sent", "")) for meta in source_prompt["meta"]]
        use_spatial, use_spatial_mask, use_spatial_type = (
            zero_spatial,
            zero_spatial_mask,
            no_spatial_type,
        )
        control_source = source_sample
    else:
        raise ValueError(mode)

    data["label_embeds"] = use_part.to(device)
    data["pos_labels"] = zero_position.to(device)
    data["color_labels"] = use_color.to(device)
    data["desc_embeds"] = use_description.to(device)
    data["spatial_text_feats"] = use_spatial.to(device)
    data["spatial_has_mask"] = use_spatial_mask.to(device)
    data["spatial_type_ids"] = use_spatial_type.to(device)
    data["mask_offset"] = torch.tensor([count], device=device, dtype=torch.long)
    if "offset" not in data:
        data["offset"] = torch.tensor(
            [data["coord"].shape[0]], device=device, dtype=torch.long
        )
    data["class_name"] = [obj["category"]]
    return data, input_sentences, control_source


def predict(point_feat, query_feat, temperature, xyz_sub, xyz_full, n_chunks):
    logits = point_feat @ query_feat.T
    zeros = torch.zeros(
        logits.shape[0], 1, device=logits.device, dtype=logits.dtype
    )
    probabilities = torch.softmax(
        torch.cat([zeros, logits], dim=1) * temperature,
        dim=1,
    )
    xyz_full = xyz_full.squeeze()
    chunk_size = xyz_full.shape[0] // n_chunks + 1
    nearest = []
    for index in range(n_chunks):
        current = xyz_full[chunk_size * index : chunk_size * (index + 1)]
        if current.numel() == 0:
            continue
        distances = torch.cdist(current.to(logits.device), xyz_sub.to(logits.device))
        nearest.append(torch.argmin(distances, dim=1))
    return (
        probabilities[torch.cat(nearest, dim=0)]
        .argmax(dim=1)
        .detach()
        .cpu()
        .numpy()
    )


def part_ious(prediction: np.ndarray, ground_truth: np.ndarray, count: int):
    values = []
    for part_id in range(1, count + 1):
        pred_mask = prediction == part_id
        gt_mask = ground_truth == part_id
        union = np.logical_or(pred_mask, gt_mask).sum()
        values.append(
            float(np.logical_and(pred_mask, gt_mask).sum() / union)
            if union
            else float("nan")
        )
    return values


def finite_mean(values):
    values = [value for value in values if not np.isnan(value)]
    return float(np.mean(values)) if values else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--fusion_mode", default="residual_color_desc_spatial_notype")
    parser.add_argument("--aligned_root", required=True)
    parser.add_argument("--parsed_root", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--modes", default=",".join(MODES))
    parser.add_argument("--sample_shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--n_chunks", type=int, default=20)
    args = parser.parse_args()

    aligned_root = Path(args.aligned_root)
    parsed_root = Path(args.parsed_root)
    output = Path(args.out_dir)
    output.mkdir(parents=True, exist_ok=True)
    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    unknown = sorted(set(modes) - set(MODES))
    if unknown:
        raise ValueError(f"unknown modes: {unknown}")

    all_samples = sorted(path.parent.name for path in aligned_root.glob("*/prompt_feat.pt"))
    parsed_samples = sorted(path.parent.name for path in parsed_root.glob("*/prompt_feat.pt"))
    if all_samples != parsed_samples:
        raise RuntimeError("aligned and parsed feature roots contain different samples")
    global_map = same_cardinality_mapping(all_samples, aligned_root)

    samples = list(all_samples)
    if args.max_samples > 0:
        rng = random.Random(args.seed)
        rng.shuffle(samples)
        samples = sorted(samples[: args.max_samples])
    samples = [
        sample
        for index, sample in enumerate(samples)
        if index % args.num_shards == args.sample_shard
    ]
    (output / f"sample_list_shard{args.sample_shard}.txt").write_text(
        "\n".join(samples) + "\n", encoding="utf-8"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    print(
        "device",
        device,
        "samples",
        len(samples),
        "modes",
        modes,
        "shard",
        args.sample_shard,
        "/",
        args.num_shards,
        flush=True,
    )
    model = load_model(args.ckpt, args.fusion_mode, device)
    temperature = float(torch.exp(model.ln_logit_scale.detach()).item())
    rows = []
    started = time.time()

    with torch.no_grad():
        for sample_index, sample in enumerate(samples, 1):
            obj = load_sample(sample, aligned_root, parsed_root, args.seed)
            count = len(obj["parts"])
            for mode in modes:
                built = build_data(obj, device, mode, aligned_root, global_map)
                if built is None:
                    continue
                data, input_sentences, control_source = built
                output_tuple = model(data, use_fusion=True)
                prediction = predict(
                    output_tuple[0],
                    output_tuple[1],
                    temperature,
                    data["coord"],
                    data["xyz_full"],
                    args.n_chunks,
                )
                values = part_ious(prediction, obj["gt_full"], count)
                for part_index, value in enumerate(values):
                    meta = obj["aligned"]["meta"][part_index]
                    parser_meta = obj["parsed"]["meta"][part_index]
                    rows.append(
                        {
                            "mode": mode,
                            "sample": sample,
                            "category": obj["category"],
                            "part_idx": part_index,
                            "part": obj["parts"][part_index],
                            "combo": meta.get("combo", ""),
                            "slot_type": meta.get("slot_type", ""),
                            "description": meta.get("sent", ""),
                            "input_description": input_sentences[part_index],
                            "spatial_type": meta.get("spatial_type", ""),
                            "parsed_part_text": parser_meta.get("parser_part_text", ""),
                            "parsed_part_zero": parser_meta.get(
                                "parser_part_should_zero", ""
                            ),
                            "control_source": control_source,
                            "iou": value,
                        }
                    )
            if sample_index % 20 == 0:
                print(
                    "processed",
                    sample_index,
                    "/",
                    len(samples),
                    "rows",
                    len(rows),
                    "elapsed",
                    round(time.time() - started, 1),
                    flush=True,
                )

    if not rows:
        raise RuntimeError("no rows evaluated")
    row_path = output / f"per_part_rows_shard{args.sample_shard}.csv"
    with row_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for mode in sorted(set(row["mode"] for row in rows)):
        group = [row for row in rows if row["mode"] == mode]
        values = [float(row["iou"]) for row in group]
        summary.append(
            {
                "mode": mode,
                "count": len(group),
                "mean_iou": finite_mean(values),
                "median_iou": float(np.nanmedian(values)),
            }
        )

    summary_path = output / f"summary_shard{args.sample_shard}.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    result = {
        "elapsed_sec": round(time.time() - started, 2),
        "seed": args.seed,
        "summary": summary,
    }
    (output / f"summary_shard{args.sample_shard}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
