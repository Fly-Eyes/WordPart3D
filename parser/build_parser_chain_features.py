#!/usr/bin/env python3
"""Build parser-chain prompt features for WordPart eval-desc experiments.

This script keeps the generated test description embedding (`desc_feats`) and
replaces selected structured branches with Qwen parser outputs. It never
modifies the original eval feature directory.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def load_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def encode_texts(texts: List[str], model, tokenizer, device, batch_size: int) -> torch.Tensor:
    outs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="encode parser part text"):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(batch, padding="max_length", truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            feat = model.get_text_features(**inputs)
        feat = feat / (feat.norm(dim=-1, keepdim=True) + 1e-12)
        outs.append(feat.cpu())
    return torch.cat(outs, dim=0) if outs else torch.empty(0, 768)


def load_part_parser(path: Path) -> Dict[str, dict]:
    out = {}
    for r in load_jsonl(path):
        rk = r.get("run_key")
        refined = r.get("postprocess_refined") or {}
        if rk:
            out[rk] = {
                "part_text": refined.get("part_text_for_siglip") or "",
                "part_should_zero": bool(refined.get("part_should_zero", True)),
                "eval": r.get("eval") or {},
                "description": r.get("description"),
            }
    return out


def load_color_parser(path: Path) -> Dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    run_keys = [str(x) for x in data["run_keys"]]
    color = data["color_labels"].astype(np.float32)
    return {rk: color[i] for i, rk in enumerate(run_keys)}


def load_position_parser(path: Path | None) -> Dict[str, np.ndarray]:
    if path is None:
        return {}
    data = np.load(path, allow_pickle=True)
    run_keys = [str(x) for x in data["run_keys"]]
    pos = data["pos_labels"].astype(np.float32)
    return {rk: pos[i] for i, rk in enumerate(run_keys)}


def build_part_embedding_cache(part_rows: Dict[str, dict], model_name: str, batch_size: int) -> Dict[str, torch.Tensor]:
    texts = sorted({v["part_text"] for v in part_rows.values() if v["part_text"] and not v["part_should_zero"]})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True).eval().to(device)
    feats = encode_texts(texts, model, tokenizer, device, batch_size)
    return {text: feats[i] for i, text in enumerate(texts)}


def variant_rules(variant: str) -> dict:
    rules = {
        "parser_chain": {"part": "qwen", "color": "qwen", "pos": "qwen"},
        "parser_chain_pos_zero": {"part": "qwen", "color": "qwen", "pos": "zero"},
        "parser_chain_gt_pos": {"part": "qwen", "color": "qwen", "pos": "gt"},
        "parser_part_color_zero": {"part": "qwen", "color": "zero", "pos": "qwen"},
        "parser_part_gt_color": {"part": "qwen", "color": "gt", "pos": "qwen"},
        "parser_part_color_gt_pos": {"part": "qwen", "color": "zero", "pos": "gt"},
        "parser_part_only": {"part": "qwen", "color": "zero", "pos": "zero"},
        "parser_color_only": {"part": "zero", "color": "qwen", "pos": "zero"},
        "parser_position_only": {"part": "zero", "color": "zero", "pos": "qwen"},
    }
    if variant not in rules:
        raise ValueError(f"unknown variant {variant}; choose from {sorted(rules)}")
    return rules[variant]


def build_variant(
    base_feat_root: Path,
    out_root: Path,
    variant: str,
    part_rows: Dict[str, dict],
    color_rows: Dict[str, np.ndarray],
    position_rows: Dict[str, np.ndarray],
    part_embed: Dict[str, torch.Tensor],
) -> dict:
    rules = variant_rules(variant)
    out_variant = out_root / variant
    out_variant.mkdir(parents=True, exist_ok=True)
    stats = {
        "variant": variant,
        "samples": 0,
        "parts": 0,
        "missing_part_rows": 0,
        "missing_color_rows": 0,
        "missing_position_rows": 0,
        "part_zero": 0,
        "color_zero": 0,
        "position_zero": 0,
    }
    for prompt_path in tqdm(sorted(base_feat_root.glob("*/prompt_feat.pt")), desc=f"build {variant}"):
        sample = prompt_path.parent.name
        pf = torch.load(prompt_path, map_location="cpu", weights_only=False)
        label_embeds = pf["label_embeds"].clone()
        pos_labels = pf["pos_labels"].clone()
        color_labels = pf["color_labels"].clone()
        meta_out = []
        for row_idx, meta in enumerate(pf["meta"]):
            part_idx = int(meta["part_idx"])
            slot_idx = int(meta["chosen_slot_index"])
            run_key = f"{sample}|{part_idx}|slot{slot_idx}"
            part_info = part_rows.get(run_key)
            color_info = color_rows.get(run_key)
            position_info = position_rows.get(run_key)

            if rules["part"] == "qwen":
                if not part_info:
                    label_embeds[row_idx, 0].zero_()
                    stats["missing_part_rows"] += 1
                elif part_info["part_should_zero"]:
                    label_embeds[row_idx, 0].zero_()
                    stats["part_zero"] += 1
                else:
                    label_embeds[row_idx, 0] = part_embed[part_info["part_text"]]
            elif rules["part"] == "zero":
                label_embeds[row_idx, 0].zero_()

            if rules["pos"] == "qwen":
                if position_info is None:
                    pos_labels[row_idx, 0].zero_()
                    stats["missing_position_rows"] += 1
                else:
                    pos_labels[row_idx, 0] = torch.from_numpy(position_info)
                    if float(pos_labels[row_idx, 0].abs().sum()) == 0.0:
                        stats["position_zero"] += 1
            elif rules["pos"] == "zero":
                pos_labels[row_idx, 0].zero_()
                stats["position_zero"] += 1
            elif rules["pos"] == "gt":
                pass

            if rules["color"] == "qwen":
                if color_info is None:
                    color_labels[row_idx, 0].zero_()
                    stats["missing_color_rows"] += 1
                else:
                    color_labels[row_idx, 0] = torch.from_numpy(color_info)
                    if float(color_labels[row_idx, 0].sum()) == 0.0:
                        stats["color_zero"] += 1
            elif rules["color"] == "zero":
                color_labels[row_idx, 0].zero_()
                stats["color_zero"] += 1
            elif rules["color"] == "gt":
                pass

            enriched = dict(meta)
            enriched.update(
                {
                    "parser_run_key": run_key,
                    "parser_variant": variant,
                    "parser_part_text": (part_info or {}).get("part_text"),
                    "parser_part_should_zero": (part_info or {}).get("part_should_zero"),
                    "parser_color_sum": float(color_labels[row_idx, 0].sum()),
                    "parser_position_abs_sum": float(pos_labels[row_idx, 0].abs().sum()),
                }
            )
            meta_out.append(enriched)
            stats["parts"] += 1

        out_dir = out_variant / sample
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "desc_feats": pf["desc_feats"],
                "label_embeds": label_embeds,
                "pos_labels": pos_labels,
                "color_labels": color_labels,
                "meta": meta_out,
            },
            out_dir / "prompt_feat.pt",
        )
        stats["samples"] += 1
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_feat_root", required=True)
    ap.add_argument("--part_parser_jsonl", required=True)
    ap.add_argument("--color_npz", required=True)
    ap.add_argument("--position_npz", default="")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--siglip_model", default="google/siglip-base-patch16-224")
    ap.add_argument("--variants", default="parser_chain,parser_chain_pos_zero,parser_chain_gt_pos,parser_part_color_zero,parser_part_gt_color")
    ap.add_argument("--batch_size", type=int, default=128)
    args = ap.parse_args()

    base_feat_root = Path(args.base_feat_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    part_rows = load_part_parser(Path(args.part_parser_jsonl))
    color_rows = load_color_parser(Path(args.color_npz))
    position_rows = load_position_parser(Path(args.position_npz) if args.position_npz else None)
    part_embed = build_part_embedding_cache(part_rows, args.siglip_model, args.batch_size)
    summaries = []
    for variant in [x.strip() for x in args.variants.split(",") if x.strip()]:
        summaries.append(build_variant(base_feat_root, out_root, variant, part_rows, color_rows, position_rows, part_embed))

    summary = {
        "base_feat_root": str(base_feat_root),
        "part_parser_jsonl": args.part_parser_jsonl,
        "color_npz": args.color_npz,
        "position_npz": args.position_npz,
        "out_root": str(out_root),
        "variants": summaries,
    }
    (out_root / "parser_chain_feature_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
