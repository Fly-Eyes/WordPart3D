#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

ROOT = Path(os.environ.get("WORDPART_ROOT", Path(__file__).resolve().parents[1]))
BASE_FEAT_DEFAULT = ROOT / "data/eval_desc_features/3dcompat_coarse/query_1of6_seed20260624"
PARSER_JSONL_DEFAULT = ROOT / "results/semantic_parser_spatial_norm_qwen_eval_v1/spatial_norm_parser_outputs.jsonl"
OUT_DEFAULT = ROOT / "results/semantic_parser_spatial_norm_qwen_eval_v1/eval_features_v5_2_spatial_norm"
DIM = 768


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_json(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def encode_texts(text_by_key: dict[str, str], model_name: str, device: torch.device, batch_size: int) -> dict[str, torch.Tensor]:
    keys = list(text_by_key)
    texts = [text_by_key[k] for k in keys]
    out = {}
    if not texts:
        return out
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModel.from_pretrained(model_name, local_files_only=True).to(device).eval()
    for i in tqdm(range(0, len(texts), batch_size), desc="encode normalized spatial text"):
        batch = texts[i : i + batch_size]
        inputs = tokenizer(batch, padding="max_length", truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            feat = model.get_text_features(**inputs)
        feat = feat / (feat.norm(dim=-1, keepdim=True) + 1e-12)
        for k, v in zip(keys[i : i + batch_size], feat.cpu()):
            out[k] = v
    return out


def build_feature_root(base_root: Path, out_root: Path, rows_by_key: dict[str, dict], embed_by_key: dict[str, torch.Tensor], force: bool) -> dict:
    if out_root.exists():
        if not force:
            raise FileExistsError(f"{out_root} exists; pass --force to replace it")
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    for prompt_path in tqdm(sorted(base_root.glob("*/prompt_feat.pt")), desc="build normalized spatial eval features"):
        sample = prompt_path.parent.name
        pf = torch.load(prompt_path, map_location="cpu", weights_only=False)
        desc_feats = pf["desc_feats"]
        n = desc_feats.shape[0]
        spatial_text_feats = torch.zeros((n, 1, DIM), dtype=desc_feats.dtype)
        spatial_has_mask = torch.zeros((n, 1), dtype=torch.float32)
        spatial_type_ids = torch.zeros((n, 1), dtype=torch.long)
        meta_out = []
        for row_idx, meta in enumerate(pf["meta"]):
            part_idx = int(meta["part_idx"])
            slot_idx = int(meta.get("chosen_slot_index", meta.get("slot_index", 0)))
            run_key = f"{sample}|{part_idx}|slot{slot_idx}"
            row = rows_by_key.get(run_key)
            enriched = dict(meta)
            enriched["spatial_norm_parser_run_key"] = run_key
            if row is None:
                stats["missing_parser_rows"] += 1
                enriched.update({"spatial_text": "", "spatial_type": None, "spatial_zero_reason": "missing_parser_row"})
            else:
                final = row.get("final") or {}
                text = final.get("spatial_text") or ""
                typ = final.get("spatial_type")
                enriched.update(
                    {
                        "spatial_text": text,
                        "spatial_type": typ,
                        "spatial_zero_reason": final.get("zero_reason") or "",
                        "spatial_qwen_error": row.get("error"),
                        "spatial_absolute_labels": final.get("absolute_labels") or [],
                        "spatial_relation": final.get("relation") or "",
                        "spatial_reference_part": final.get("reference_part") or "",
                    }
                )
                if text and run_key in embed_by_key:
                    spatial_text_feats[row_idx, 0] = embed_by_key[run_key].to(dtype=desc_feats.dtype)
                    spatial_has_mask[row_idx, 0] = 1.0
                    spatial_type_ids[row_idx, 0] = 1 if typ == "relative" else 0
                    stats["spatial_nonzero"] += 1
                    stats[f"type_{typ or 'unknown'}"] += 1
                else:
                    stats["spatial_zero"] += 1
            meta_out.append(enriched)
            stats["parts"] += 1
        out_dir = out_root / sample
        out_dir.mkdir(parents=True, exist_ok=True)
        obj = dict(pf)
        obj["spatial_text_feats"] = spatial_text_feats
        obj["spatial_has_mask"] = spatial_has_mask
        obj["spatial_type_ids"] = spatial_type_ids
        obj["meta"] = meta_out
        torch.save(obj, out_dir / "prompt_feat.pt")
        stats["samples"] += 1
    return dict(stats)


def validate_feature_root(root: Path) -> dict:
    stats = Counter()
    examples = []
    for prompt_path in sorted(root.glob("*/prompt_feat.pt")):
        pf = torch.load(prompt_path, map_location="cpu", weights_only=False)
        for key in ("spatial_text_feats", "spatial_has_mask", "spatial_type_ids"):
            if key not in pf:
                raise RuntimeError(f"missing {key} in {prompt_path}")
        st = pf["spatial_text_feats"]
        hm = pf["spatial_has_mask"]
        ti = pf["spatial_type_ids"]
        if st.ndim != 3 or st.shape[-1] != DIM:
            raise RuntimeError(f"bad spatial_text_feats shape {tuple(st.shape)} in {prompt_path}")
        if hm.shape != st.shape[:2]:
            raise RuntimeError(f"bad spatial_has_mask shape {tuple(hm.shape)} in {prompt_path}")
        if ti.shape != st.shape[:2]:
            raise RuntimeError(f"bad spatial_type_ids shape {tuple(ti.shape)} in {prompt_path}")
        if not torch.isfinite(st).all():
            raise RuntimeError(f"non-finite spatial_text_feats in {prompt_path}")
        stats["samples"] += 1
        stats["parts"] += int(st.shape[0])
        stats["mask_nonzero"] += int((hm > 0).sum().item())
        stats["type_relative"] += int(((hm > 0) & (ti == 1)).sum().item())
        stats["type_absolute"] += int(((hm > 0) & (ti == 0)).sum().item())
        if len(examples) < 30:
            for meta in pf.get("meta", []):
                if meta.get("spatial_text"):
                    examples.append(meta)
                    if len(examples) >= 30:
                        break
    return {"stats": dict(stats), "examples": examples}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parser_jsonl", default=str(PARSER_JSONL_DEFAULT))
    ap.add_argument("--base_feat_root", default=str(BASE_FEAT_DEFAULT))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--siglip_model", default="google/siglip-base-patch16-224")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    rows = list(read_jsonl(Path(args.parser_jsonl)))
    rows_by_key = {r["run_key"]: r for r in rows if r.get("run_key")}
    text_by_key = {}
    for key, row in rows_by_key.items():
        final = row.get("final") or {}
        text = final.get("spatial_text") or ""
        if text:
            text_by_key[key] = text
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"rows={len(rows_by_key)} spatial_texts={len(text_by_key)} device={device}", flush=True)
    embed_by_key = encode_texts(text_by_key, args.siglip_model, device, args.batch_size)
    out_root = Path(args.out)
    stats = build_feature_root(Path(args.base_feat_root), out_root, rows_by_key, embed_by_key, args.force)
    validation = validate_feature_root(out_root)
    summary = {"parser_jsonl": str(args.parser_jsonl), "feature_root": str(out_root), "build_stats": stats, "validation": validation}
    write_json(out_root.parent / "feature_validation_norm.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
