# training/train_ddp.py

import os
import sys
from pathlib import Path
import random
import argparse
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from contextlib import nullcontext
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from wordpart_paths import ORGFIND3D_CKPT, ensure_project_paths
ensure_project_paths()

from training.dataset import PromptPart3DDataset
from model.network import PromptPart3DNetwork
from model.training.loss import DistillLossContrastive
from release_module.training.loss_canonical_color import CanonicalColorLoss
from release_module.training.loss_bbox import PointBasedBBoxOffsetLoss
from release_module.training.data_release import collate_fn


def setup_ddp(rank: int, world_size: int, port: int) -> None:
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(port)
    dist.init_process_group('nccl', rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup_ddp() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def seed_everything(seed: int, rank: int) -> None:
    full_seed = seed + rank
    random.seed(full_seed)
    np.random.seed(full_seed)
    torch.manual_seed(full_seed)
    torch.cuda.manual_seed_all(full_seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_dir',        default='results/wordpart_ddp')
    parser.add_argument('--pretrained_path', default=ORGFIND3D_CKPT)
    parser.add_argument('--continue_path',   default=None, type=str)
    parser.add_argument('--init_model_path', default=None, type=str,
                        help='Load model weights only, without optimizer/scheduler state.')
    parser.add_argument('--n_epoch',         type=int,   default=200)
    parser.add_argument('--batch_size',      type=int,   default=16)
    parser.add_argument('--lr',              type=float, default=5e-4)
    parser.add_argument('--eta_min',         type=float, default=5e-5)
    parser.add_argument('--num_workers',     type=int,   default=4)
    parser.add_argument('--save_every',      type=int,   default=10)
    parser.add_argument('--log_every',       type=int,   default=50)
    parser.add_argument('--seed',            type=int,   default=123)
    parser.add_argument('--ddp_port',        type=int,   default=29500)
    parser.add_argument('--lambda_h',        type=float, default=1.0)
    parser.add_argument('--lambda_ca',       type=float, default=0.2)
    parser.add_argument('--lambda_cb',       type=float, default=5.0)
    parser.add_argument('--drop_ca_last_n',  type=int,   default=30)
    parser.add_argument('--use_aug',         type=int,   default=1, choices=[0, 1])
    parser.add_argument('--normalize_cloud', type=int,   default=1, choices=[0, 1])
    parser.add_argument('--n_mov_avg',       type=int,   default=5)
    parser.add_argument('--fusion_mode',     default='legacy', choices=['legacy', 'residual_partonly', 'residual_attr', 'residual_attr_desc', 'residual_color_desc', 'residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair'])
    parser.add_argument('--train_data_root', default=None, type=str,
                        help='Override WordPart prompt feature train_data root.')
    parser.add_argument('--accum_steps',     type=int, default=1)
    parser.add_argument('--semantic_desc_only_prob', type=float, default=0.0,
                        help='After normal slot sampling, drop part/pos/color and keep desc only with this probability.')
    parser.add_argument('--semantic_partial_dropout_prob', type=float, default=0.0,
                        help='After normal slot sampling, randomly drop one structured branch with this probability.')
    parser.add_argument('--semantic_keep_fixed_part', type=int, default=1, choices=[0, 1],
                        help='Keep fixed {Part}/{Part} of {Obj} slots untouched by semantic dropout.')
    parser.add_argument('--semantic_anchor_slot_prob', type=float, default=0.0,
                        help='Bias sampled semantic slots toward fixed {Part}/{Part} of {Obj} anchors.')
    parser.add_argument('--lambda_part_query', type=float, default=0.0,
                        help='Auxiliary contrastive loss weight for raw sampled part prompt query.')
    parser.add_argument('--part_query_detach_backbone', type=int, default=1, choices=[0, 1],
                        help='Detach backbone features for raw part query auxiliary loss.')
    parser.add_argument('--lambda_part_desc_query', type=float, default=0.0,
                        help='Auxiliary contrastive loss weight for fused part+desc query with zero color/spatial.')
    parser.add_argument('--part_desc_query_detach_backbone', type=int, default=1, choices=[0, 1],
                        help='Detach backbone features for fused part+desc query auxiliary loss.')
    parser.add_argument('--lambda_desc_query', type=float, default=0.0,
                        help='Auxiliary contrastive loss weight for desc-only fused query.')
    parser.add_argument('--desc_query_detach_backbone', type=int, default=1, choices=[0, 1],
                        help='Detach backbone features for desc-only query auxiliary loss.')
    parser.add_argument('--lambda_spatial_query', type=float, default=0.0,
                        help='Auxiliary contrastive loss weight for spatial-only fused query.')
    parser.add_argument('--lambda_part_spatial_query', type=float, default=0.0,
                        help='Auxiliary contrastive loss weight for part+spatial fused query.')
    parser.add_argument('--spatial_query_detach_backbone', type=int, default=1, choices=[0, 1],
                        help='Detach backbone features for spatial auxiliary losses.')
    parser.add_argument('--spatial_aux_present_only', type=int, default=0, choices=[0, 1],
                        help='If 1, compute spatial auxiliary losses only on masks with spatial_has_mask=1.')
    parser.add_argument('--spatial_aux_present_weight', type=float, default=1.0,
                        help='Extra multiplier for spatial auxiliary losses after present-only filtering.')
    parser.add_argument('--train_fusion_only', type=int, default=0, choices=[0, 1],
                        help='If 1, freeze backbone/decoder and optimize only fusion parameters.')
    parser.add_argument('--freeze_fusion', type=int, default=0, choices=[0, 1],
                        help='If 1, freeze fusion parameters while training the remaining model.')
    parser.add_argument('--freeze_fusion_grad_epochs', type=float, default=0.0,
                        help='Suppress fusion gradients for this many initial epochs, then jointly train in the same optimizer/scheduler.')
    parser.add_argument('--lambda_olddot_mask', type=float, default=0.0,
                        help='Dense BCE+Dice supervision weight on the original query-feature dot point-feature path.')
    parser.add_argument('--olddot_mask_warmup_epochs', type=float, default=2.0,
                        help='Linearly ramp lambda_olddot_mask over this many epochs.')
    parser.add_argument('--olddot_mask_include_part_query', type=int, default=1, choices=[0, 1],
                        help='Also apply old-dot mask loss to the raw sampled label/part query embeddings.')
    parser.add_argument('--temp_min', type=float, default=1.0,
                        help='Clamp exp(ln_logit_scale) to at least this value after optimizer steps.')
    parser.add_argument('--temp_max', type=float, default=100.0,
                        help='Clamp exp(ln_logit_scale) to at most this value after optimizer steps.')
    parser.add_argument('--extra_save_epochs', default='', type=str,
                        help='Comma-separated epochs to save in addition to save_every/final.')
    return parser.parse_args()



def migrate_spatial_type_embed_if_needed(state, target_state):
    key = 'fusion.spatial_type_embed.weight'
    if key not in state or key not in target_state:
        return state
    src = state[key]
    dst = target_state[key]
    if tuple(src.shape) == tuple(dst.shape):
        return state
    if src.ndim == 2 and dst.ndim == 2 and src.shape[1] == dst.shape[1] and src.shape[0] == 2 and dst.shape[0] == 3:
        new_weight = dst.clone()
        new_weight[:2] = src
        new_weight[2].zero_()
        state = dict(state)
        state[key] = new_weight
        return state
    state = {k: v for k, v in state.items() if k != key}
    return state


def filter_spatial_present_aux_inputs(query, data):
    """Select only query/mask targets whose sampled slot has spatial text.

    DistillLossContrastive expects query embeddings and mask2pt targets in the
    same flattened object order. We keep the point offsets unchanged and filter
    each object's mask2pt rows to match the selected query rows.
    """
    spatial_mask = data.get('spatial_has_mask', None)
    mask_pts = data.get('mask2pt', None)
    if spatial_mask is None or mask_pts is None:
        return query, mask_pts, query.shape[0]
    present = spatial_mask.reshape(-1) > 0.5
    if present.numel() != query.shape[0]:
        raise RuntimeError(
            f'spatial_has_mask/query size mismatch: {present.numel()} vs {query.shape[0]}'
        )
    n_present = int(present.sum().item())
    if n_present == 0:
        return None, None, 0
    query_chunks = []
    mask_chunks = []
    cursor = 0
    for mask_pt in mask_pts:
        n = mask_pt.shape[0]
        sel = present[cursor:cursor + n]
        query_chunks.append(query[cursor:cursor + n][sel])
        # mask2pt rows may still be CPU tensors; use a CPU bool index for safety.
        mask_chunks.append(mask_pt[sel.detach().cpu()])
        cursor += n
    return torch.cat(query_chunks, dim=0), mask_chunks, n_present


def olddot_dense_mask_loss(point_feat, query_feat, point_offsets, query_offsets, mask_pts, ln_logit_scale):
    """BCE+Dice on the original old-dot eval path, object by object.

    This intentionally uses only query_feat @ point_feat.T * temperature. It adds
    no new readout head, so any improvement must move the old hidden space itself.
    """
    temp = torch.exp(ln_logit_scale).to(dtype=point_feat.dtype, device=point_feat.device)
    zero = point_feat.new_tensor(0.0)
    losses = []
    bces = []
    dices = []
    p0 = 0
    q0 = 0
    for obj_idx, (p1_t, q1_t) in enumerate(zip(point_offsets, query_offsets)):
        p1 = int(p1_t.item())
        q1 = int(q1_t.item())
        if p1 <= p0 or q1 <= q0:
            p0 = p1
            q0 = q1
            continue
        target = mask_pts[obj_idx].to(device=point_feat.device, dtype=point_feat.dtype, non_blocking=True)
        logits = (query_feat[q0:q1] @ point_feat[p0:p1].transpose(0, 1)) * temp
        if logits.shape != target.shape:
            raise RuntimeError(f'olddot target/logit shape mismatch: {tuple(logits.shape)} vs {tuple(target.shape)}')
        bce = F.binary_cross_entropy_with_logits(logits, target)
        prob = torch.sigmoid(logits)
        inter = (prob * target).sum(dim=1)
        denom = prob.sum(dim=1) + target.sum(dim=1)
        dice = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
        losses.append(bce + dice)
        bces.append(bce.detach())
        dices.append(dice.detach())
        p0 = p1
        q0 = q1
    if not losses:
        return zero, zero.detach(), zero.detach()
    return torch.stack(losses).mean(), torch.stack(bces).mean(), torch.stack(dices).mean()


def train_worker(rank: int, world_size: int, args: argparse.Namespace) -> None:
    if args.accum_steps < 1:
        raise ValueError('--accum_steps must be >= 1')
    use_ddp = world_size > 1
    print(f'[rank {rank}] 进程启动', flush=True)

    if use_ddp:
        print(f'[rank {rank}] 开始init_process_group port={args.ddp_port}', flush=True)
        setup_ddp(rank, world_size, args.ddp_port)
        print(f'[rank {rank}] init_process_group完成', flush=True)

    try:
        seed_everything(args.seed, rank)

        if rank == 0:
            os.makedirs(args.ckpt_dir, exist_ok=True)
            print(f'保存检查点到: {args.ckpt_dir}', flush=True)

        # ── 数据集 ──
        print(f'[rank {rank}] 开始加载数据集', flush=True)
        dataset = PromptPart3DDataset(
            semantic_desc_only_prob=args.semantic_desc_only_prob,
            semantic_partial_dropout_prob=args.semantic_partial_dropout_prob,
            semantic_keep_fixed_part=bool(args.semantic_keep_fixed_part),
            semantic_anchor_slot_prob=args.semantic_anchor_slot_prob,
            semantic_dropout_branches=('part', 'color') if args.fusion_mode in ('residual_color_desc', 'residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair') else ('part', 'pos', 'color'),
            require_spatial=(args.fusion_mode in ('residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair')),
            train_data_root=args.train_data_root if args.train_data_root else __import__('wordpart_paths').WORDPART_TRAIN_DATA_ROOT,
        )
        sampler = DistributedSampler(dataset, shuffle=True) if use_ddp else None
        loader = DataLoader(
            dataset,
            batch_size=min(args.batch_size, len(dataset)),
            shuffle=(sampler is None),
            sampler=sampler,
            collate_fn=collate_fn,
            num_workers=args.num_workers,
            persistent_workers=(args.num_workers > 0),
            drop_last=True,
        )
        if rank == 0:
            print(f'数据集大小: {len(dataset)}, 每epoch步数: {len(loader)}', flush=True)

        # ── 模型 ──
        print(f'[rank {rank}] 开始初始化模型', flush=True)
        model = PromptPart3DNetwork(args=args).cuda(rank)
        print(f'[rank {rank}] 模型初始化完成', flush=True)

        # ── 加载预训练权重（每个rank独立加载）──
        if args.pretrained_path and os.path.exists(args.pretrained_path):
            print(f'[rank {rank}] 开始加载预训练权重', flush=True)
            ckpt = torch.load(args.pretrained_path, map_location=f'cuda:{rank}', weights_only=False)
            state = ckpt.get('model_state_dict', ckpt)
            new_state = {'backbone.' + k: v for k, v in state.items()}
            missing, unexpected = model.load_state_dict(new_state, strict=False)
            if rank == 0:
                print(f'加载预训练权重: missing={len(missing)}, unexpected={len(unexpected)}', flush=True)
        else:
            if rank == 0:
                print('未找到预训练权重，从头训练', flush=True)

        # ── DDP包装 ──
        if args.init_model_path and os.path.exists(args.init_model_path):
            if rank == 0:
                print(f'?????????: {args.init_model_path}', flush=True)
            init_ckpt = torch.load(args.init_model_path, map_location=f'cuda:{rank}', weights_only=False)
            init_state = init_ckpt.get('model_state_dict', init_ckpt.get('state_dict', init_ckpt)) if isinstance(init_ckpt, dict) else init_ckpt
            if all(k.startswith('module.') for k in init_state.keys()):
                init_state = {k[len('module.'):]: v for k, v in init_state.items()}
            init_state = migrate_spatial_type_embed_if_needed(init_state, model.state_dict())
            missing, unexpected = model.load_state_dict(init_state, strict=False)
            if rank == 0:
                print(f'???????????: missing={len(missing)}, unexpected={len(unexpected)}', flush=True)
                if missing:
                    print(f'???missing??: {missing[:8]}', flush=True)
                if unexpected:
                    print(f'???unexpected??: {unexpected[:8]}', flush=True)

        if args.train_fusion_only:
            for name, param in model.named_parameters():
                param.requires_grad = name.startswith('fusion.')
            if rank == 0:
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                total = sum(p.numel() for p in model.parameters())
                print(f'Train fusion only: trainable={trainable}, total={total}', flush=True)
        elif args.freeze_fusion:
            for name, param in model.named_parameters():
                if name.startswith('fusion.'):
                    param.requires_grad = False
            if rank == 0:
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                frozen_fusion = sum(
                    p.numel() for name, p in model.named_parameters() if name.startswith('fusion.')
                )
                print(
                    f'Freeze fusion: trainable={trainable}, frozen_fusion={frozen_fusion}',
                    flush=True,
                )

        if use_ddp:
            print(f'[rank {rank}] 开始DDP包装', flush=True)
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[rank],
                find_unused_parameters=True,
            )
            print(f'[rank {rank}] DDP包装完成', flush=True)

        # ── 优化器和调度器 ──
        optimizer_params = [p for p in model.parameters() if p.requires_grad]
        if not optimizer_params:
            raise RuntimeError('No trainable parameters selected')
        optimizer = optim.Adam(optimizer_params, lr=args.lr)
        updates_per_epoch = (len(loader) + args.accum_steps - 1) // args.accum_steps
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=updates_per_epoch * args.n_epoch,
            eta_min=args.eta_min,
        )
        if rank == 0:
            print(f'Fusion mode: {args.fusion_mode}', flush=True)
            print(f'Freeze fusion gradients for initial epochs: {args.freeze_fusion_grad_epochs}', flush=True)
            print(f'Gradient accumulation: accum_steps={args.accum_steps}, updates_per_epoch={updates_per_epoch}', flush=True)
            print(
                'Semantic dropout: '
                f'desc_only={args.semantic_desc_only_prob}, '
                f'partial={args.semantic_partial_dropout_prob}, '
                f'keep_fixed_part={args.semantic_keep_fixed_part}, '
                f'anchor_slot_prob={args.semantic_anchor_slot_prob}',
                flush=True,
            )
            print(
                'Part query aux: '
                f'lambda={args.lambda_part_query}, '
                f'detach_backbone={args.part_query_detach_backbone}',
                flush=True,
            )
            print(
                'Part+desc fused query aux: '
                f'lambda={args.lambda_part_desc_query}, '
                f'detach_backbone={args.part_desc_query_detach_backbone}',
                flush=True,
            )
            print(
                'Desc query aux: '
                f'lambda={args.lambda_desc_query}, '
                f'detach_backbone={args.desc_query_detach_backbone}',
                flush=True,
            )
            print(
                'Spatial query aux: '
                f'lambda_spatial={args.lambda_spatial_query}, '
                f'lambda_part_spatial={args.lambda_part_spatial_query}, '
                f'detach_backbone={args.spatial_query_detach_backbone}, '
                f'present_only={args.spatial_aux_present_only}, '
                f'present_weight={args.spatial_aux_present_weight}',
                flush=True,
            )
            print(
                'Old-dot dense mask: '
                f'lambda={args.lambda_olddot_mask}, '
                f'warmup_epochs={args.olddot_mask_warmup_epochs}, '
                f'include_part_query={args.olddot_mask_include_part_query}, '
                f'temp_clamp=[{args.temp_min}, {args.temp_max}], '
                f'extra_save_epochs={args.extra_save_epochs}',
                flush=True,
            )

        # ── 断点续训 ──
        start_epoch = 0
        if args.continue_path and os.path.exists(args.continue_path):
            if rank == 0:
                print(f'从断点继续训练: {args.continue_path}', flush=True)
            resume = torch.load(args.continue_path, map_location=f'cuda:{rank}', weights_only=False)
            raw_model = model.module if use_ddp else model
            raw_model.load_state_dict(resume['model_state_dict'], strict=False)
            optimizer.load_state_dict(resume['optimizer_state_dict'])
            if 'scheduler_state_dict' in resume:
                scheduler.load_state_dict(resume['scheduler_state_dict'])
            start_epoch = resume.get('epoch', 0)
            if rank == 0:
                print(f'从epoch {start_epoch} 继续训练', flush=True)

        # ── 损失函数 ──
        loss_h  = DistillLossContrastive().cuda(rank)
        loss_ca = CanonicalColorLoss().cuda(rank)
        loss_cb = PointBasedBBoxOffsetLoss().cuda(rank)
        extra_save_epochs = {
            int(x.strip()) for x in args.extra_save_epochs.split(',') if x.strip()
        }

        if rank == 0:
            print('开始训练循环', flush=True)

        # ── 训练循环 ──
        global_step = 0
        for epoch in range(start_epoch, args.n_epoch):
            if use_ddp:
                sampler.set_epoch(epoch)

            model.train()
            epoch_losses = []
            use_ca = (epoch < args.n_epoch - args.drop_ca_last_n)
            optimizer.zero_grad(set_to_none=True)

            for step, data in enumerate(loader):
                for k in data:
                    if isinstance(data[k], torch.Tensor):
                        data[k] = data[k].cuda(rank, non_blocking=True)

                window_start = step - (step % args.accum_steps)
                current_window = min(args.accum_steps, len(loader) - window_start)
                update_step = ((step + 1) % args.accum_steps == 0) or (step + 1 == len(loader))
                sync_context = (
                    model.no_sync()
                    if use_ddp and hasattr(model, 'no_sync') and not update_step
                    else nullcontext()
                )

                with sync_context:
                    lmask_item = 0.0
                    lmask_bce_item = 0.0
                    lmask_dice_item = 0.0
                    mask_weight = 0.0
                    # forward pass
                    backbone_feat, fused_label_embeds, canoncolor_out, decoder_offset, \
                        bbox_pred, bbox_offset, ln_logit_scale = model(data, use_fusion=True)

                    lh = loss_h(
                        backbone_feat,
                        data['offset'],
                        fused_label_embeds,
                        data['mask2pt'],
                        ln_logit_scale,
                    )
                    loss = args.lambda_h * lh

                    if args.lambda_part_query > 0:
                        part_query = data.get('label_embeds', None)
                        if part_query is not None:
                            part_backbone_feat = backbone_feat.detach() if args.part_query_detach_backbone else backbone_feat
                            lpart = loss_h(
                                part_backbone_feat,
                                data['offset'],
                                part_query,
                                data['mask2pt'],
                                ln_logit_scale,
                            )
                            loss = loss + args.lambda_part_query * lpart

                    if args.lambda_part_desc_query > 0:
                        raw_model = model.module if use_ddp else model
                        part_desc_query = raw_model.build_part_desc_query(data)
                        if part_desc_query is not None:
                            part_desc_backbone_feat = backbone_feat.detach() if args.part_desc_query_detach_backbone else backbone_feat
                            lpart_desc = loss_h(
                                part_desc_backbone_feat,
                                data['offset'],
                                part_desc_query,
                                data['mask2pt'],
                                ln_logit_scale,
                            )
                            loss = loss + args.lambda_part_desc_query * lpart_desc

                    if args.lambda_desc_query > 0:
                        raw_model = model.module if use_ddp else model
                        desc_query = raw_model.build_desc_only_query(data)
                        if desc_query is not None:
                            desc_backbone_feat = backbone_feat.detach() if args.desc_query_detach_backbone else backbone_feat
                            ldesc = loss_h(
                                desc_backbone_feat,
                                data['offset'],
                                desc_query,
                                data['mask2pt'],
                                ln_logit_scale,
                            )
                            loss = loss + args.lambda_desc_query * ldesc

                    if args.lambda_spatial_query > 0:
                        raw_model = model.module if use_ddp else model
                        spatial_query = raw_model.build_spatial_only_query(data)
                        if spatial_query is not None:
                            spatial_mask2pt = data['mask2pt']
                            spatial_aux_scale = args.spatial_aux_present_weight if args.spatial_aux_present_only else 1.0
                            if args.spatial_aux_present_only:
                                spatial_query, spatial_mask2pt, _ = filter_spatial_present_aux_inputs(spatial_query, data)
                            if spatial_query is not None:
                                spatial_backbone_feat = backbone_feat.detach() if args.spatial_query_detach_backbone else backbone_feat
                                lspatial = loss_h(
                                    spatial_backbone_feat,
                                    data['offset'],
                                    spatial_query,
                                    spatial_mask2pt,
                                    ln_logit_scale,
                                )
                                loss = loss + args.lambda_spatial_query * spatial_aux_scale * lspatial

                    if args.lambda_part_spatial_query > 0:
                        raw_model = model.module if use_ddp else model
                        part_spatial_query = raw_model.build_part_spatial_query(data)
                        if part_spatial_query is not None:
                            part_spatial_mask2pt = data['mask2pt']
                            part_spatial_aux_scale = args.spatial_aux_present_weight if args.spatial_aux_present_only else 1.0
                            if args.spatial_aux_present_only:
                                part_spatial_query, part_spatial_mask2pt, _ = filter_spatial_present_aux_inputs(part_spatial_query, data)
                            if part_spatial_query is not None:
                                part_spatial_backbone_feat = backbone_feat.detach() if args.spatial_query_detach_backbone else backbone_feat
                                lpart_spatial = loss_h(
                                    part_spatial_backbone_feat,
                                    data['offset'],
                                    part_spatial_query,
                                    part_spatial_mask2pt,
                                    ln_logit_scale,
                                )
                                loss = loss + args.lambda_part_spatial_query * part_spatial_aux_scale * lpart_spatial

                    if use_ca and canoncolor_out is not None:
                        try:
                            lca = loss_ca(
                                canoncolor_out,
                                data['canoncial_color'],
                                data['offset'],
                                data['mask2pt'],
                            )
                            loss = loss + args.lambda_ca * lca
                        except Exception as e:
                            if rank == 0:
                                print(f'lca????: {e}', flush=True)

                    if bbox_pred is not None:
                        try:
                            lcb = loss_cb(
                                bbox_pred,
                                data['coord'],
                                data['offset'],
                                data['mask2pt'],
                            )
                            loss = loss + args.lambda_cb * lcb
                        except Exception as e:
                            if rank == 0:
                                print(f'lcb????: {e}', flush=True)

                    if args.lambda_olddot_mask > 0:
                        progress_epoch = epoch + float(step + 1) / max(1, len(loader))
                        if args.olddot_mask_warmup_epochs > 0:
                            mask_weight = args.lambda_olddot_mask * min(
                                1.0,
                                progress_epoch / args.olddot_mask_warmup_epochs,
                            )
                        else:
                            mask_weight = args.lambda_olddot_mask
                        mask_losses = []
                        mask_bces = []
                        mask_dices = []
                        lmask, lbce, ldice = olddot_dense_mask_loss(
                            backbone_feat,
                            fused_label_embeds,
                            data['offset'],
                            data['mask_offset'],
                            data['mask2pt'],
                            ln_logit_scale,
                        )
                        mask_losses.append(lmask)
                        mask_bces.append(lbce)
                        mask_dices.append(ldice)
                        if args.olddot_mask_include_part_query:
                            part_query = data.get('label_embeds', None)
                            if part_query is not None:
                                lmask_part, lbce_part, ldice_part = olddot_dense_mask_loss(
                                    backbone_feat,
                                    part_query,
                                    data['offset'],
                                    data['mask_offset'],
                                    data['mask2pt'],
                                    ln_logit_scale,
                                )
                                mask_losses.append(lmask_part)
                                mask_bces.append(lbce_part)
                                mask_dices.append(ldice_part)
                        lmask_total = torch.stack(mask_losses).mean()
                        loss = loss + mask_weight * lmask_total
                        lmask_item = float(lmask_total.detach().item())
                        lmask_bce_item = float(torch.stack(mask_bces).mean().item())
                        lmask_dice_item = float(torch.stack(mask_dices).mean().item())

                    raw_loss_item = loss.detach().item()
                    (loss / current_window).backward()

                if update_step:
                    if epoch < args.freeze_fusion_grad_epochs:
                        raw_model = model.module if use_ddp else model
                        for name, param in raw_model.named_parameters():
                            if name.startswith('fusion.'):
                                param.grad = None
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    if args.temp_max > args.temp_min > 0:
                        raw_model = model.module if use_ddp else model
                        raw_model.backbone.ln_logit_scale.data.clamp_(
                            float(np.log(args.temp_min)),
                            float(np.log(args.temp_max)),
                        )
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1

                epoch_losses.append(raw_loss_item)

                if rank == 0 and step % args.log_every == 0:
                    temp = float(torch.exp(ln_logit_scale.detach()).item())
                    print(
                        f'Epoch {epoch+1}/{args.n_epoch} '
                        f'Step {step}/{len(loader)} '
                        f'Accum: {(step % args.accum_steps) + 1}/{current_window} '
                        f'Update: {global_step} '
                        f'Loss: {raw_loss_item:.4f} '
                        f'Lmask: {lmask_item:.4f} '
                        f'MaskBCE: {lmask_bce_item:.4f} '
                        f'MaskDice: {lmask_dice_item:.4f} '
                        f'Wmask: {mask_weight:.4f} '
                        f'LR: {scheduler.get_last_lr()[0]:.6f} '
                        f'Temp: {temp:.2f}',
                        flush=True
                    )

            # ── epoch结束汇总loss ──
            if use_ddp:
                loss_tensor = torch.tensor(np.mean(epoch_losses), device=rank)
                all_losses = [torch.zeros_like(loss_tensor) for _ in range(world_size)]
                dist.all_gather(all_losses, loss_tensor)
                avg_loss = float(np.mean([l.item() for l in all_losses]))
            else:
                avg_loss = float(np.mean(epoch_losses))

            if rank == 0:
                print(f'[Epoch {epoch+1}/{args.n_epoch}] 平均损失: {avg_loss:.4f}', flush=True)

                if (epoch + 1) % args.save_every == 0 or (epoch + 1) in extra_save_epochs or epoch == args.n_epoch - 1:
                    ckpt_path = os.path.join(args.ckpt_dir, f'epoch_{epoch+1}.pth')
                    raw_model = model.module if use_ddp else model
                    torch.save({
                        'epoch': epoch + 1,
                        'model_state_dict': raw_model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'loss': avg_loss,
                        'lntemperature': raw_model.backbone.ln_logit_scale.detach(),
                    }, ckpt_path)
                    print(f'保存检查点: {ckpt_path}', flush=True)

            # 每20个epoch清理GPU缓存
            if (epoch + 1) % 20 == 0:
                torch.cuda.empty_cache()
                if rank == 0:
                    print(f'[Epoch {epoch+1}] GPU缓存已清理', flush=True)

    finally:
        if use_ddp:
            cleanup_ddp()


def main() -> None:
    args = parse_args()
    world_size = torch.cuda.device_count()
    print(f'检测到 {world_size} 张GPU', flush=True)

    if world_size > 1:
        print('使用DDP多卡训练', flush=True)
        mp.spawn(
            train_worker,
            args=(world_size, args),
            nprocs=world_size,
            join=True,
        )
    else:
        print('单卡训练', flush=True)
        train_worker(rank=0, world_size=1, args=args)


if __name__ == '__main__':
    main()
