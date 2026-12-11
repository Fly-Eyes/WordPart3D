# training/dataset.py

import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from wordpart_paths import (
    COSMO3D_TRAIN_ROOT as TRAIN_ROOT,
    WORDPART_TRAIN_DATA_ROOT as TRAIN_DATA_ROOT,
    WORDPART_LABELS_ROOT as LABELS_ROOT,
    ensure_project_paths,
)
ensure_project_paths()

from model.data.augmentation import (
    CenterShift, RandomScale, RandomRotate, RandomFlip,
    RandomJitter, ChromaticAutoContrast, ChromaticTranslation,
    ChromaticJitter, GridSample, NormalizeColor, Add, ToTensor, Collect,
)

NUM_DESC        = 6


def prep_points(xyz, rgb, normal, mask2pt, canonical_color=None):
    xyz_changed = np.concatenate(
        [-xyz[:, 0:1], xyz[:, 2:3], xyz[:, 1:2]], axis=1
    )
    data_dict = {
        'coord':           xyz_changed,
        'color':           rgb,
        'normal':          normal,
        'mask2pt':         mask2pt,
        'canoncial_color': canonical_color,
    }
    data_dict = CenterShift(apply_z=True)(data_dict)
    data_dict = RandomScale(scale=[0.8, 1.2], anisotropic=True)(data_dict)
    data_dict = RandomRotate(angle=[-1, 1], axis='z', center=[0, 0, 0], p=1)(data_dict)
    data_dict = RandomRotate(angle=[-1, 1], axis='x', p=1)(data_dict)
    data_dict = RandomRotate(angle=[-1, 1], axis='y', p=1)(data_dict)
    data_dict = RandomFlip(p=0.5)(data_dict)
    data_dict = RandomJitter(sigma=0.005, clip=0.02)(data_dict)
    data_dict = ChromaticAutoContrast(p=0.2, blend_factor=None)(data_dict)
    data_dict = ChromaticTranslation(p=0.95, ratio=0.05)(data_dict)
    data_dict = ChromaticJitter(p=0.95, std=0.05)(data_dict)
    data_dict = GridSample(grid_size=0.02, hash_type='fnv', mode='train',
                           return_grid_coord=True)(data_dict)
    data_dict = CenterShift(apply_z=False)(data_dict)
    data_dict = NormalizeColor()(data_dict)
    data_dict = Add(keys_dict=dict(condition='S3DIS'))(data_dict)
    data_dict = ToTensor()(data_dict)
    data_dict = Collect(
        keys=('coord', 'grid_coord', 'mask2pt', 'canoncial_color'),
        offset_keys_dict={'offset': 'coord', 'mask_offset': 'mask2pt'},
        feat_keys=('color', 'normal'),
    )(data_dict)
    return data_dict


class PromptPart3DDataset(Dataset):
    """
    WordPart training dataset.
    四分支语义信息均从 prompt_feat.pt 读取：
        * 部件（label_embeds）: [num_parts, 6, 768]，含part_zeros置零
        * 描述（desc_embeds）:  [num_parts, 6, 768]，SigLIP描述句子embedding
        * 位置（pos_labels）:   [num_parts, 6, 6]，6D bbox，含置零
        * 颜色（color_labels）: [num_parts, 6, 512]，颜色直方图，含置零
    每个part随机抽1个index（0~5），对应四个分支同步采样
    """

    def __init__(
        self,
        train_root=TRAIN_ROOT,
        train_data_root=TRAIN_DATA_ROOT,
        labels_root=LABELS_ROOT,
        semantic_desc_only_prob=0.0,
        semantic_partial_dropout_prob=0.0,
        semantic_keep_fixed_part=True,
        semantic_dropout_branches=('part', 'pos', 'color'),
        semantic_anchor_slot_prob=0.0,
        semantic_fixed_slot=-1,
        require_spatial=False,
    ):
        self.train_root      = train_root
        self.train_data_root = train_data_root
        self.labels_root     = labels_root
        self.semantic_desc_only_prob = float(semantic_desc_only_prob)
        self.semantic_partial_dropout_prob = float(semantic_partial_dropout_prob)
        self.semantic_keep_fixed_part = bool(semantic_keep_fixed_part)
        self.semantic_dropout_branches = tuple(semantic_dropout_branches)
        self.semantic_anchor_slot_prob = float(semantic_anchor_slot_prob)
        self.semantic_fixed_slot = int(semantic_fixed_slot)
        self.require_spatial = bool(require_spatial)
        valid_branches = {'part', 'pos', 'color'}
        if not self.semantic_dropout_branches or any(b not in valid_branches for b in self.semantic_dropout_branches):
            raise ValueError(f'invalid semantic_dropout_branches: {self.semantic_dropout_branches}')
        if self.semantic_desc_only_prob < 0 or self.semantic_partial_dropout_prob < 0:
            raise ValueError('semantic dropout probabilities must be non-negative')
        if self.semantic_anchor_slot_prob < 0 or self.semantic_anchor_slot_prob > 1.0:
            raise ValueError('semantic_anchor_slot_prob must be in [0, 1]')
        if self.semantic_fixed_slot >= NUM_DESC:
            raise ValueError(f'semantic_fixed_slot must be < {NUM_DESC}')
        if self.semantic_desc_only_prob + self.semantic_partial_dropout_prob > 1.0:
            raise ValueError('semantic_desc_only_prob + semantic_partial_dropout_prob must be <= 1')

        self.samples = []
        for s in sorted(os.listdir(train_data_root)):
            pts_path    = os.path.join(train_root, s, 'points.pt')
            prompt_path = os.path.join(train_data_root, s, 'prompt_feat.pt')
            if os.path.exists(pts_path) and os.path.exists(prompt_path):
                self.samples.append(s)
        print(f'有效样本数：{len(self.samples)}')
        if self.semantic_desc_only_prob or self.semantic_partial_dropout_prob:
            print(
                'Semantic dropout: '
                f'desc_only={self.semantic_desc_only_prob}, '
                f'partial={self.semantic_partial_dropout_prob}, '
                f'keep_fixed_part={self.semantic_keep_fixed_part}, '
                f'branches={self.semantic_dropout_branches}'
            )
        if self.semantic_anchor_slot_prob:
            print(
                'Semantic anchor slot sampling: '
                f'prob={self.semantic_anchor_slot_prob} '
                '(slots 0/1 = {Part}/{Part} of {Obj})'
            )
        if self.semantic_fixed_slot >= 0:
            print(
                'Semantic fixed slot sampling: '
                f'slot={self.semantic_fixed_slot} '
                '(slot 0 = bare {Part})'
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample_name = self.samples[idx]
        base        = os.path.join(self.train_root, sample_name)
        prompt_path = os.path.join(self.train_data_root, sample_name, 'prompt_feat.pt')
        label_path  = os.path.join(self.labels_root, f'{sample_name}.npz')

        # ── 读取原始点云数据 ──
        pts  = torch.load(f'{base}/points.pt',      map_location='cpu', weights_only=False).numpy()
        rgb  = torch.load(f'{base}/rgb.pt',         map_location='cpu', weights_only=False).numpy() * 255
        norm = torch.load(f'{base}/normals.pt',     map_location='cpu', weights_only=False).numpy()
        mask = torch.load(f'{base}/mask2points.pt', map_location='cpu', weights_only=False).numpy()

        # ── 部件名和category ──
        with open(f'{base}/mask_labels.txt') as f:
            parts = f.read().splitlines()
        label_data = np.load(label_path, allow_pickle=True)
        category   = str(label_data['category'][0])

        # ── 读取四分支预处理特征 ──
        prompt_feat  = torch.load(prompt_path, map_location='cpu', weights_only=False)
        desc_feats   = prompt_feat['desc_feats']    # [num_parts, 6, 768]
        pos_labels   = prompt_feat['pos_labels']    # [num_parts, 6, 6]
        color_labels = prompt_feat['color_labels']  # [num_parts, 6, 512]
        label_embeds_all = prompt_feat['label_embeds']  # [num_parts, 6, 768]
        has_spatial = all(k in prompt_feat for k in ('spatial_text_feats', 'spatial_has_mask', 'spatial_type_ids'))
        spatial_text_feats = prompt_feat.get('spatial_text_feats', None)
        spatial_has_mask_all = prompt_feat.get('spatial_has_mask', None)
        spatial_type_ids_all = prompt_feat.get('spatial_type_ids', None)
        num_parts    = desc_feats.shape[0]

        # ── 每个part独立随机抽1个index（0~5），四分支同步采样 ──
        if self.semantic_fixed_slot >= 0:
            chosen_idx = torch.full((num_parts,), self.semantic_fixed_slot, dtype=torch.long)
        else:
            chosen_idx  = torch.randint(0, NUM_DESC, (num_parts,))  # [num_parts]
        if self.semantic_anchor_slot_prob > 0 and self.semantic_fixed_slot < 0:
            anchor_mask = torch.rand(num_parts) < self.semantic_anchor_slot_prob
            if torch.any(anchor_mask):
                anchor_idx = torch.randint(0, 2, (num_parts,))
                chosen_idx[anchor_mask] = anchor_idx[anchor_mask]
        part_arange = torch.arange(num_parts)

        desc_embeds  = desc_feats[part_arange, chosen_idx]      # [num_parts, 768]
        pos_tensor   = pos_labels[part_arange, chosen_idx]      # [num_parts, 6]
        color_tensor = color_labels[part_arange, chosen_idx]    # [num_parts, 512]
        label_embeds = label_embeds_all[part_arange, chosen_idx] # [num_parts, 768]
        if has_spatial:
            spatial_text = spatial_text_feats[part_arange, chosen_idx]
            spatial_mask = spatial_has_mask_all[part_arange, chosen_idx].float()
            spatial_type = spatial_type_ids_all[part_arange, chosen_idx].long()
        else:
            if self.require_spatial:
                raise RuntimeError(f'v5 spatial mode requires spatial fields in {prompt_path}')
            spatial_text = torch.zeros_like(desc_embeds)
            spatial_mask = torch.zeros(num_parts, dtype=torch.float32)
            spatial_type = torch.zeros(num_parts, dtype=torch.long)

        if self.semantic_desc_only_prob or self.semantic_partial_dropout_prob:
            self._apply_semantic_dropout(label_embeds, pos_tensor, color_tensor, chosen_idx)

        # ── 典范颜色 ──
        canonical_color = ((pts - pts.min(0)) /
                           (pts.max(0) - pts.min(0) + 1e-8)).astype(np.float32)

        # ── 数据增强 ──
        point_dict = prep_points(pts, rgb, norm, mask, canonical_color)

        # ── 组装输出（四分支）──
        point_dict['label_embeds'] = label_embeds   # [num_parts, 768]  部件分支
        point_dict['desc_embeds']  = desc_embeds    # [num_parts, 768]  描述分支
        point_dict['pos_labels']   = pos_tensor     # [num_parts, 6]    位置分支
        point_dict['color_labels'] = color_tensor   # [num_parts, 512]  颜色分支
        point_dict['spatial_text_feats'] = spatial_text      # [num_parts, 768]  spatial text branch
        point_dict['spatial_has_mask']   = spatial_mask      # [num_parts]       spatial valid mask
        point_dict['spatial_type_ids']   = spatial_type      # [num_parts]       absolute=0, relative=1
        point_dict['semantic_slot_ids']  = chosen_idx        # [num_parts]       sampled description slot
        point_dict['labels']       = parts
        point_dict['class_name']   = category

        return point_dict

    def _apply_semantic_dropout(self, label_embeds, pos_tensor, color_tensor, chosen_idx):
        """Drop structured slots after slot sampling while keeping desc_embeds intact."""
        num_parts = chosen_idx.shape[0]
        protected = torch.zeros(num_parts, dtype=torch.bool)
        if self.semantic_keep_fixed_part:
            # slot 0/1 are fixed {Part}/{Part} of {Obj}; keep them as stable Part anchors.
            protected = chosen_idx < 2

        active = ~protected
        if not torch.any(active):
            return

        rand = torch.rand(num_parts)
        desc_only = active & (rand < self.semantic_desc_only_prob)
        partial = active & (
            rand >= self.semantic_desc_only_prob
        ) & (
            rand < self.semantic_desc_only_prob + self.semantic_partial_dropout_prob
        )

        if torch.any(desc_only):
            label_embeds[desc_only] = 0.0
            pos_tensor[desc_only] = 0.0
            color_tensor[desc_only] = 0.0

        if torch.any(partial):
            partial_idx = torch.nonzero(partial, as_tuple=False).flatten()
            drop_branch = torch.randint(0, len(self.semantic_dropout_branches), (partial_idx.numel(),))
            for branch_idx, branch_name in enumerate(self.semantic_dropout_branches):
                selected = partial_idx[drop_branch == branch_idx]
                if not torch.any(drop_branch == branch_idx):
                    continue
                if branch_name == 'part':
                    label_embeds[selected] = 0.0
                elif branch_name == 'pos':
                    pos_tensor[selected] = 0.0
                elif branch_name == 'color':
                    color_tensor[selected] = 0.0
