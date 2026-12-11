from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

WORDPART_ROOT = Path(os.environ.get("WORDPART_ROOT", Path(__file__).resolve().parents[1]))
COSMO3D_ROOT = Path(os.environ.get("COSMO3D_ROOT", WORDPART_ROOT / "third_party" / "cosmo3d"))
if str(WORDPART_ROOT) not in sys.path:
    sys.path.insert(0, str(WORDPART_ROOT))
if str(COSMO3D_ROOT) not in sys.path:
    sys.path.insert(1, str(COSMO3D_ROOT))

from model.network import PromptPart3DNetwork
from evaluation.public_benchmark_adapter import (
    Eval3dcom,
    EvalPartNetE,
    EvalShapeNetPart,
    collate_fn,
)
from model.evaluation.core import compute_3d_iou_upsample as _reference_compute_3d_iou_upsample

# Fastdata evaluator: SigLIP loading/caching is handled in tmp.cosmo_data_fast.

def compute_3d_iou_upsample(
        pred,
        part_text_embeds,
        temperature,
        cat,
        xyz_sub,
        xyz_full,
        gt_full,
        panoptic=False,
        N_CHUNKS=1,
        visualize_seg=False,
        visualize_all_heatmap=False,
        xyz_visualization=None,
        savepath=None,
        ):
    if visualize_seg or visualize_all_heatmap or savepath is not None:
        return _reference_compute_3d_iou_upsample(
            pred,
            part_text_embeds,
            temperature,
            cat,
            xyz_sub,
            xyz_full,
            gt_full,
            panoptic=panoptic,
            N_CHUNKS=N_CHUNKS,
            visualize_seg=visualize_seg,
            visualize_all_heatmap=visualize_all_heatmap,
            xyz_visualization=xyz_visualization,
            savepath=savepath,
        )

    device = pred.device
    xyz_full = xyz_full.squeeze()
    logits = pred @ part_text_embeds.T
    if panoptic:
        pred_softmax = torch.nn.Softmax(dim=1)(logits * temperature)
    else:
        zero_logits = torch.zeros(logits.shape[0], 1, device=device, dtype=logits.dtype)
        pred_softmax = torch.nn.Softmax(dim=1)(torch.cat([zero_logits, logits], dim=1) * temperature)

    xyz_sub_dev = xyz_sub.to(device=device, non_blocking=True).float()
    xyz_full_dev = xyz_full.to(device=device, non_blocking=True).float()
    sub_norm = (xyz_sub_dev * xyz_sub_dev).sum(dim=1).view(1, -1)
    n_chunks = max(1, int(N_CHUNKS))
    chunk_len = xyz_full_dev.shape[0] // n_chunks + 1
    closest_idx_list = []
    for i in range(n_chunks):
        cur_chunk = xyz_full_dev[chunk_len * i: chunk_len * (i + 1)]
        if cur_chunk.numel() == 0:
            continue
        cur_norm = (cur_chunk * cur_chunk).sum(dim=1, keepdim=True)
        dist2 = cur_norm + sub_norm - 2.0 * (cur_chunk @ xyz_sub_dev.T)
        closest_idx_list.append(torch.argmin(dist2, dim=1))
    all_nn_idxs = torch.cat(closest_idx_list, dim=0)
    all_probs = pred_softmax[all_nn_idxs]

    if panoptic:
        pred_full = all_probs.argmax(dim=1).cpu() + 1
    else:
        pred_full = all_probs.argmax(dim=1).cpu()

    gt_cpu = gt_full.squeeze().cpu()
    acc = ((pred_full == gt_cpu) * 1).sum() / pred_full.shape[0]
    pred_np = pred_full.numpy()
    label_np = gt_cpu.numpy()
    part_ious = []
    for part in range(part_text_embeds.shape[0]):
        intersection = np.sum(np.logical_and(pred_np == part + 1, label_np == part + 1))
        union = np.sum(np.logical_or(pred_np == part + 1, label_np == part + 1))
        if union > 0:
            part_ious.append(intersection / float(union))
    return float(np.mean(part_ious)) if part_ious else 0.0, float(acc.item())


PARTNET_CATEGORIES: Dict[str, int] = {
    "Bottle": 16, "Box": 17, "Bucket": 18, "Camera": 19, "Cart": 20, "Chair": 21,
    "Clock": 22, "CoffeeMachine": 23, "Dishwasher": 24, "Dispenser": 25, "Display": 26,
    "Eyeglasses": 27, "Faucet": 28, "FoldingChair": 29, "Globe": 30, "Kettle": 31,
    "Keyboard": 32, "KitchenPot": 33, "Knife": 34, "Lamp": 35, "Laptop": 36,
    "Lighter": 37, "Microwave": 38, "Mouse": 39, "Oven": 40, "Pen": 41, "Phone": 42,
    "Pliers": 43, "Printer": 44, "Refrigerator": 45, "Remote": 46, "Safe": 47,
    "Scissors": 48, "Stapler": 49, "StorageFurniture": 50, "Suitcase": 51, "Switch": 52,
    "Table": 53, "Toaster": 54, "Toilet": 55, "TrashCan": 56, "USB": 57,
    "WashingMachine": 58, "Window": 59, "Door": 60,
}

SHAPENETPART_CATEGORIES: Dict[str, int] = {
    "airplane": 0, "bag": 1, "cap": 2, "car": 3, "chair": 4, "earphone": 5,
    "guitar": 6, "knife": 7, "lamp": 8, "laptop": 9, "motorbike": 10, "mug": 11,
    "pistol": 12, "rocket": 13, "skateboard": 14, "table": 15,
}

DEFAULT_DATA_ROOTS = {
    "3dcompat200": COSMO3D_ROOT / "dataset" / "3dcompat200",
    "shapenetpart": COSMO3D_ROOT / "dataset" / "shapenetpart",
    "partnet": COSMO3D_ROOT / "dataset" / "partnet",
}


class IndexedDataset(Dataset):
    def __init__(self, dataset: Dataset, category: str):
        self.dataset = dataset
        self.category = category

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        item = self.dataset[idx]
        item["_eval_category"] = self.category
        item["_eval_index"] = int(idx)
        item["mask_offset"] = torch.tensor([item["label_embeds"].shape[0]], dtype=torch.long)
        item["full_offset"] = torch.tensor([item["xyz_full"].shape[0]], dtype=torch.long)
        return item


def normalize_state_dict(state):
    if isinstance(state, dict):
        state = state.get("model_state_dict", state.get("state_dict", state))
    if isinstance(state, dict) and all(k.startswith("module.") for k in state):
        state = {k[7:]: v for k, v in state.items()}
    return state


def load_wordpart_model(checkpoint_path: str, fusion_mode: str, device: torch.device):
    args = SimpleNamespace(fusion_mode=fusion_mode)
    model = PromptPart3DNetwork(args=args)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(normalize_state_dict(ckpt), strict=False)
    print(f"Loaded WordPart checkpoint: {checkpoint_path}", flush=True)
    print(f"Missing keys: {len(missing)} Unexpected keys: {len(unexpected)}", flush=True)
    if missing:
        print("Missing examples:", missing[:10], flush=True)
    if unexpected:
        print("Unexpected examples:", unexpected[:10], flush=True)
    return model.to(device).eval()


def apply_semantic_inputs(data: dict, device: torch.device, semantic_eval_mode: str) -> None:
    n_parts = int(data["label_embeds"].shape[0])
    dim = int(data["label_embeds"].shape[-1])
    data["color_labels"] = torch.zeros(n_parts, 512, device=device)
    if semantic_eval_mode == "prompt_only":
        data["desc_embeds"] = torch.zeros(n_parts, dim, device=device)
    elif semantic_eval_mode == "full_prompt":
        # WordPart-Full protocol: the benchmark prompt is both the primary
        # semantic query and the auxiliary text description; color/spatial are
        # absent for CoSMo3D-style benchmark prompts.
        data["desc_embeds"] = data["label_embeds"].clone()
    else:
        raise ValueError(f"Unsupported semantic_eval_mode: {semantic_eval_mode}")
    data["spatial_text_feats"] = torch.zeros(n_parts, dim, device=device)
    data["spatial_has_mask"] = torch.zeros(n_parts, device=device, dtype=torch.bool)
    data["spatial_type_ids"] = torch.full((n_parts,), 2, device=device, dtype=torch.long)
    if "mask_offset" not in data:
        data["mask_offset"] = torch.tensor([n_parts], device=device, dtype=torch.long)
    if "offset" not in data:
        data["offset"] = torch.tensor([data["coord"].shape[0]], device=device, dtype=torch.long)


def move_single_to_device(data: dict, device: torch.device, semantic_eval_mode: str) -> dict:
    moved = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor) and "full" not in key and key != "xyz_visualization":
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    apply_semantic_inputs(moved, device, semantic_eval_mode)
    return moved


def predict_iou(model, data: dict, n_chunks: int, panoptic: bool) -> float:
    temp = float(torch.exp(model.ln_logit_scale.detach()).item())
    net_out = model(data, use_fusion=True)
    if isinstance(net_out, tuple):
        point_feat, query_feat = net_out[0], net_out[1]
    else:
        point_feat, query_feat = net_out, data["label_embeds"]
    miou, _ = compute_3d_iou_upsample(
        point_feat,
        query_feat,
        temp,
        data["class_name"][0] if isinstance(data["class_name"], list) else data["class_name"],
        data["coord"],
        data["xyz_full"],
        data["gt_full"],
        panoptic=panoptic,
        N_CHUNKS=n_chunks,
        visualize_seg=False,
        savepath=None,
        visualize_all_heatmap=False,
        xyz_visualization=data["xyz_visualization"],
    )
    return float(miou)


def _range_from_offsets(offsets: torch.Tensor, index: int) -> tuple[int, int]:
    end = int(offsets[index].item())
    start = int(offsets[index - 1].item()) if index > 0 else 0
    return start, end


def _as_python_list(value) -> list:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().reshape(-1).tolist()
    if isinstance(value, list):
        return value
    return [value]


def predict_batch_ious(model, data: dict, n_chunks: int, panoptic: bool) -> List[float]:
    temp = float(torch.exp(model.ln_logit_scale.detach()).item())
    net_out = model(data, use_fusion=True)
    point_feat, query_feat = (net_out[0], net_out[1]) if isinstance(net_out, tuple) else (net_out, data["label_embeds"])
    n_samples = len(data["class_name"]) if isinstance(data["class_name"], list) else 1
    ious: List[float] = []
    for i in range(n_samples):
        p0, p1 = _range_from_offsets(data["offset"], i)
        q0, q1 = _range_from_offsets(data["mask_offset"], i)
        f0, f1 = _range_from_offsets(data["full_offset"], i)
        cls = data["class_name"][i] if isinstance(data["class_name"], list) else data["class_name"]
        miou, _ = compute_3d_iou_upsample(
            point_feat[p0:p1],
            query_feat[q0:q1],
            temp,
            cls,
            data["coord"][p0:p1],
            data["xyz_full"][f0:f1],
            data["gt_full"][f0:f1],
            panoptic=panoptic,
            N_CHUNKS=n_chunks,
            visualize_seg=False,
            savepath=None,
            visualize_all_heatmap=False,
            xyz_visualization=data["xyz_visualization"][f0:f1] if isinstance(data.get("xyz_visualization"), torch.Tensor) else data.get("xyz_visualization"),
        )
        ious.append(float(miou))
    return ious


def iter_category_specs(args) -> List[Tuple[int, str]]:
    benchmark = args.benchmark
    data_root = str(Path(args.data_root) if args.data_root else DEFAULT_DATA_ROOTS[benchmark])

    if benchmark == "3dcompat200":
        names = sorted(x for x in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, x)))
    elif benchmark == "shapenetpart":
        names = list(SHAPENETPART_CATEGORIES)
    elif benchmark == "partnet":
        names = list(PARTNET_CATEGORIES)
    else:
        raise ValueError(f"Unsupported benchmark: {benchmark}")
    if args.max_categories > 0:
        names = names[:args.max_categories]
    specs = [(rank, name) for rank, name in enumerate(names)]
    if args.category_shard:
        specs = [(rank, name) for rank, name in specs if rank % args.num_shards == args.sample_shard]
    return specs


def build_single_category(args, category: str) -> Tuple[Dataset, bool, int]:
    benchmark = args.benchmark
    data_root = str(Path(args.data_root) if args.data_root else DEFAULT_DATA_ROOTS[benchmark])
    decorated = not args.plain_prompt
    if benchmark == "3dcompat200":
        return (
            Eval3dcom(
                data_root=data_root,
                category=category,
                datatype=args.d3com_datatype,
                apply_rotation=args.rotate,
                decorated=decorated,
            ),
            False,
            10,
        )
    if benchmark == "shapenetpart":
        return (
            EvalShapeNetPart(
                data_path=data_root,
                class_choice=category,
                apply_rotation=args.rotate,
                subset=args.subset,
                decorated=decorated,
                use_tuned_prompt=False,
            ),
            True,
            1,
        )
    if benchmark == "partnet":
        return (
            EvalPartNetE(
                data_root=data_root,
                category=category,
                apply_rotation=args.rotate,
                subset=args.subset,
                decorated=decorated,
            ),
            False,
            10,
        )
    raise ValueError(f"Unsupported benchmark: {benchmark}")


def apply_limits_and_shard(dataset: Dataset, max_samples: int, category_rank: int, args) -> Dataset:
    indices = list(range(len(dataset)))
    if max_samples > 0:
        indices = indices[:max_samples]
    if args.num_shards > 1 and not args.category_shard:
        indices = [
            idx for local_pos, idx in enumerate(indices)
            if (category_rank + local_pos) % args.num_shards == args.sample_shard
        ]
    return Subset(dataset, indices)


def evaluate(args) -> List[dict]:
    args.checkpoint_path = str(Path(args.checkpoint_path).expanduser().resolve())
    args.out_dir = str(Path(args.out_dir).expanduser().resolve())
    if args.data_root:
        args.data_root = str(Path(args.data_root).expanduser().resolve())
    os.chdir(COSMO3D_ROOT)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_wordpart_model(args.checkpoint_path, args.fusion_mode, device)
    category_specs = iter_category_specs(args)

    rows: List[dict] = []
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_all = time.time()
    processed = 0

    with torch.no_grad():
        for category_rank, category in category_specs:
            print(f"building category rank={category_rank} name={category}", flush=True)
            base_ds, panoptic, default_chunks = build_single_category(args, category)
            if len(base_ds) == 0:
                continue
            ds = apply_limits_and_shard(base_ds, args.max_samples_per_category, category_rank, args)
            if len(ds) == 0:
                continue
            wrapped = IndexedDataset(ds, category)
            loader = DataLoader(
                wrapped,
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=args.num_workers,
                drop_last=False,
            )
            category_ious = []
            cat_start = time.time()
            for sample in loader:
                sample = move_single_to_device(sample, device, args.semantic_eval_mode)
                sample_ious = predict_batch_ious(model, sample, args.n_chunks or default_chunks, panoptic)
                eval_indices = _as_python_list(sample["_eval_index"])
                for miou, sample_index in zip(sample_ious, eval_indices):
                    rows.append({
                        "benchmark": args.benchmark,
                        "d3com_datatype": args.d3com_datatype if args.benchmark == "3dcompat200" else "",
                        "pose": "rotated" if args.rotate else "canonical",
                        "prompt": "plain" if args.plain_prompt else "decorated",
                        "category": category,
                        "sample_index": int(sample_index),
                        "miou": miou,
                    })
                    category_ious.append(miou)
                    processed += 1
                if processed % args.log_every == 0:
                    print(f"processed={processed} elapsed={time.time() - start_all:.1f}s", flush=True)
            if category_ious:
                print(
                    f"[{args.benchmark}/{category}] n={len(category_ious)} "
                    f"mIoU={np.mean(category_ious):.6f} time={time.time() - cat_start:.2f}s",
                    flush=True,
                )
    write_outputs(args, rows, time.time() - start_all)
    return rows


def write_outputs(args, rows: List[dict], elapsed: float) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_sample = out_dir / "per_sample.csv"
    with per_sample.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["benchmark", "d3com_datatype", "pose", "prompt", "category", "sample_index", "miou"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    by_cat: Dict[str, List[float]] = {}
    for row in rows:
        by_cat.setdefault(row["category"], []).append(float(row["miou"]))

    summary_rows = []
    for category, vals in sorted(by_cat.items()):
        summary_rows.append({"category": category, "n": len(vals), "mean_miou": float(np.mean(vals))})
    all_vals = [float(row["miou"]) for row in rows]
    summary_rows.append({"category": "Average", "n": len(all_vals), "mean_miou": float(np.mean(all_vals)) if all_vals else 0.0})

    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["category", "n", "mean_miou"])
        writer.writeheader()
        writer.writerows(summary_rows)

    avg = float(np.mean(all_vals)) if all_vals else 0.0
    (out_dir / "summary.txt").write_text(
        f"benchmark={args.benchmark}\n"
        f"d3com_datatype={args.d3com_datatype}\n"
        f"pose={'rotated' if args.rotate else 'canonical'}\n"
        f"prompt={'plain' if args.plain_prompt else 'decorated'}\n"
        f"semantic_eval_mode={args.semantic_eval_mode}\n"
        f"samples={len(all_vals)}\n"
        f"average_miou={avg:.6f}\n"
        f"elapsed_sec={elapsed:.2f}\n",
        encoding="utf-8",
    )
    print(f"FINAL average_miou={avg:.6f} samples={len(all_vals)} elapsed={elapsed:.2f}s", flush=True)


def parse_args():
    parser = argparse.ArgumentParser("WordPart v5.6 all-benchmark evaluator")
    parser.add_argument("--benchmark", required=True, choices=["3dcompat200", "shapenetpart", "partnet"])
    parser.add_argument("--d3com_datatype", default="coarse", choices=["coarse", "fine"])
    parser.add_argument("--data_root", default=None)
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--fusion_mode", default="residual_color_desc_spatial_notype")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--plain_prompt", action="store_true")
    parser.add_argument(
        "--semantic_eval_mode",
        default="prompt_only",
        choices=["prompt_only", "full_prompt"],
        help=(
            "prompt_only: desc/color/spatial are zero, matching the controlled "
            "CoSMo3D-style prompt-only comparison. full_prompt: label_embeds "
            "and desc_embeds both receive the benchmark prompt, matching the "
            "WordPart-Full text semantic protocol."
        ),
    )
    parser.add_argument("--subset", action="store_true")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--sample_shard", type=int, default=0)
    parser.add_argument("--num_shards", type=int, default=1)
    parser.add_argument("--category_shard", action="store_true")
    parser.add_argument("--max_categories", type=int, default=0)
    parser.add_argument("--max_samples_per_category", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--n_chunks", type=int, default=0)
    parser.add_argument("--log_every", type=int, default=20)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
