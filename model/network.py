# model/network.py

import sys
from pathlib import Path
import torch
import torch.nn as nn
from dataclasses import asdict

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from wordpart_paths import ensure_project_paths
ensure_project_paths()

from model.backbone.pt3.model import PointSemSeg
from release_module.decoder.ptstextnet2 import (
    PointCloudTextCanoncolorWodecoderTransformer,
    PointCloudTextCanoncolorWodecoderTransformerConfig,
)
from model.fusion import PromptFusionModule


class PromptPart3DNetwork(nn.Module):

    def __init__(self, args, dim=768, pos_dim=6, color_dim=512):
        super().__init__()
        self.backbone = PointSemSeg(args=args, dim_output=dim)
        cfg = PointCloudTextCanoncolorWodecoderTransformerConfig()
        self.decoder = PointCloudTextCanoncolorWodecoderTransformer(asdict(cfg))
        self.fusion = PromptFusionModule(dim=dim, pos_dim=pos_dim, color_dim=color_dim)
        self.fusion_mode = getattr(args, 'fusion_mode', 'legacy')
        # 不直接赋值ln_logit_scale，用property避免DDP重复注册参数

    @property
    def ln_logit_scale(self):
        """通过property访问，不注册为独立参数"""
        return self.backbone.ln_logit_scale

    def build_desc_only_query(self, data):
        if self.fusion_mode not in ('residual_attr_desc', 'residual_color_desc', 'residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair'):
            return None
        desc_feat = data.get('desc_embeds', None)
        if desc_feat is None:
            return None
        zero_part = torch.zeros_like(data['label_embeds'])
        zero_pos = None if self.fusion_mode in ('residual_color_desc', 'residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair') else (
            torch.zeros_like(data['pos_labels']) if data.get('pos_labels', None) is not None else None
        )
        zero_color = torch.zeros_like(data['color_labels']) if data.get('color_labels', None) is not None else None
        return self.fusion(
            part_feat=zero_part,
            pos_feat=zero_pos,
            color_feat=zero_color,
            desc_feat=desc_feat,
            spatial_text_feat=data.get('spatial_text_feats', None) if self.fusion_mode in ('residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair') else None,
            spatial_type_ids=data.get('spatial_type_ids', None) if self.fusion_mode in ('residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair') else None,
            spatial_has_mask=data.get('spatial_has_mask', None) if self.fusion_mode in ('residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair') else None,
            mode=self.fusion_mode,
        )

    def build_spatial_only_query(self, data):
        if self.fusion_mode not in ('residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair'):
            return None
        spatial_feat = data.get('spatial_text_feats', None)
        if spatial_feat is None:
            return None
        zero_part = torch.zeros_like(data['label_embeds'])
        zero_color = torch.zeros_like(data['color_labels']) if data.get('color_labels', None) is not None else None
        zero_desc = torch.zeros_like(data['desc_embeds']) if data.get('desc_embeds', None) is not None else None
        return self.fusion(
            part_feat=zero_part,
            pos_feat=None,
            color_feat=zero_color,
            desc_feat=zero_desc,
            spatial_text_feat=spatial_feat,
            spatial_type_ids=data.get('spatial_type_ids', None),
            spatial_has_mask=data.get('spatial_has_mask', None),
            mode=self.fusion_mode,
        )

    def build_part_spatial_query(self, data):
        if self.fusion_mode not in ('residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair'):
            return None
        spatial_feat = data.get('spatial_text_feats', None)
        if spatial_feat is None:
            return None
        zero_color = torch.zeros_like(data['color_labels']) if data.get('color_labels', None) is not None else None
        zero_desc = torch.zeros_like(data['desc_embeds']) if data.get('desc_embeds', None) is not None else None
        return self.fusion(
            part_feat=data['label_embeds'],
            pos_feat=None,
            color_feat=zero_color,
            desc_feat=zero_desc,
            spatial_text_feat=spatial_feat,
            spatial_type_ids=data.get('spatial_type_ids', None),
            spatial_has_mask=data.get('spatial_has_mask', None),
            mode=self.fusion_mode,
        )

    def build_part_desc_query(self, data):
        if self.fusion_mode not in ('residual_attr_desc', 'residual_color_desc', 'residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair'):
            return None
        desc_feat = data.get('desc_embeds', None)
        if desc_feat is None:
            return None
        zero_color = torch.zeros_like(data['color_labels']) if data.get('color_labels', None) is not None else None
        zero_spatial = torch.zeros_like(data['spatial_text_feats']) if data.get('spatial_text_feats', None) is not None else None
        zero_spatial_mask = torch.zeros_like(data['spatial_has_mask']) if data.get('spatial_has_mask', None) is not None else None
        zero_spatial_type = torch.zeros_like(data['spatial_type_ids']) if data.get('spatial_type_ids', None) is not None else None
        return self.fusion(
            part_feat=data['label_embeds'],
            pos_feat=None,
            color_feat=zero_color,
            desc_feat=desc_feat,
            spatial_text_feat=zero_spatial,
            spatial_type_ids=zero_spatial_type,
            spatial_has_mask=zero_spatial_mask,
            mode=self.fusion_mode,
        )

    def forward(self, data, use_fusion=True):
        # 1. 骨干网络提取点云特征
        backbone_feat = self.backbone(data)

        # 2. 四分支融合
        if use_fusion:
            desc_feat = data.get('desc_embeds', None) if self.fusion_mode in ('residual_attr_desc', 'residual_color_desc', 'residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair') else None
            fused_label_embeds = self.fusion(
                part_feat=data['label_embeds'],
                pos_feat=None if self.fusion_mode in ('residual_color_desc', 'residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair') else data.get('pos_labels', None),
                color_feat=data.get('color_labels', None),
                desc_feat=desc_feat,
                spatial_text_feat=data.get('spatial_text_feats', None) if self.fusion_mode in ('residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair') else None,
                spatial_type_ids=data.get('spatial_type_ids', None) if self.fusion_mode in ('residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair') else None,
                spatial_has_mask=data.get('spatial_has_mask', None) if self.fusion_mode in ('residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair') else None,
                mode=self.fusion_mode,
            )
        else:
            fused_label_embeds = data['label_embeds']

        # 3. 典范嵌入分支
        backbone_feat_out, canoncolor_out, decoder_offset, bbox_pred, bbox_offset = self.decoder(
            data['coord'],
            backbone_feat,
            fused_label_embeds,
            data['offset'],
            data['mask_offset'],
        )

        return (
            backbone_feat,
            fused_label_embeds,
            canoncolor_out,
            decoder_offset,
            bbox_pred,
            bbox_offset,
            self.backbone.ln_logit_scale * 1.0, 
        )
