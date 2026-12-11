# model/fusion.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class PromptFusionModule(nn.Module):
    """
    Semantic query fusion module.

    legacy mode keeps the original WordPart behavior.
    residual_partonly mode preserves the raw part embedding as an identity path
    and learns only a small residual adapter.
    residual_attr mode adds a gated position/color residual on top of the
    v3 part path. residual_color_desc removes the structured position path
    and lets description carry position semantics.
    """

    def __init__(self, dim=768, pos_dim=6, color_dim=512):
        super().__init__()

        # ?????bbox_center+size [6] -> [768]
        self.pos_encoder = nn.Sequential(
            nn.Linear(pos_dim, 256),
            nn.ReLU(),
            nn.Linear(256, dim),
        )

        # ?????????? [512] -> [768]
        self.color_encoder = nn.Sequential(
            nn.Linear(color_dim, 256),
            nn.ReLU(),
            nn.Linear(256, dim),
        )

        # ?? WordPart ???????????????
        self.fusion_proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )

        # v3 residual part-only adapter. Gate starts from exact identity.
        self.part_adapter = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.part_residual_gate = nn.Parameter(torch.tensor(0.0))

        # v4.1: gated position/color attribute residual. Starts disabled.
        self.attr_adapter = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.attr_residual_gate = nn.Parameter(torch.tensor(0.0))

        # v4.2-A: optional description residual on top of v4.1. Starts disabled.
        self.desc_adapter = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.desc_residual_gate = nn.Parameter(torch.tensor(0.0))

        # v5: spatial text residual. Uses only absolute/relative type embeddings;
        # no-space samples are masked to exact zero after the adapter.
        self.spatial_adapter = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.spatial_type_embed = nn.Embedding(3, dim)
        self.spatial_residual_gate = nn.Parameter(torch.tensor(0.0))

        # v5.6.7: optional part-spatial interaction residual. Starts disabled
        # so loading a v5.6 checkpoint preserves the original prediction.
        self.part_spatial_pair_adapter = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.part_spatial_pair_gate = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        part_feat,
        pos_feat=None,
        color_feat=None,
        desc_feat=None,
        spatial_text_feat=None,
        spatial_type_ids=None,
        spatial_has_mask=None,
        mode='legacy',
    ):
        if mode == 'legacy':
            fused = part_feat.clone()

            if pos_feat is not None:
                fused = fused + self.pos_encoder(pos_feat)

            if color_feat is not None:
                fused = fused + self.color_encoder(color_feat)

            if desc_feat is not None:
                fused = fused + desc_feat

            return self.fusion_proj(fused)

        if mode == 'residual_partonly':
            delta = self.part_adapter(part_feat)
            fused = part_feat + self.part_residual_gate * delta
            return F.normalize(fused, dim=-1)

        if mode in ('residual_attr', 'residual_attr_desc', 'residual_color_desc', 'residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair'):
            part_delta = self.part_adapter(part_feat)
            part_base = part_feat + self.part_residual_gate * part_delta

            attr_feat = torch.zeros_like(part_feat)
            if mode not in ('residual_color_desc', 'residual_color_desc_spatial') and pos_feat is not None:
                attr_feat = attr_feat + self.pos_encoder(pos_feat)
            if color_feat is not None:
                attr_feat = attr_feat + self.color_encoder(color_feat)
            attr_delta = self.attr_adapter(attr_feat)

            fused = part_base + self.attr_residual_gate * attr_delta
            if mode in ('residual_attr_desc', 'residual_color_desc', 'residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair') and desc_feat is not None:
                fused = fused + self.desc_residual_gate * self.desc_adapter(desc_feat)
            if mode in ('residual_color_desc_spatial', 'residual_color_desc_spatial_nomask', 'residual_color_desc_spatial_notype', 'residual_color_desc_spatial_pair') and spatial_text_feat is not None:
                spatial_delta = self.spatial_adapter(spatial_text_feat)
                if mode != 'residual_color_desc_spatial_notype' and spatial_type_ids is not None:
                    max_type = 2 if mode == 'residual_color_desc_spatial_nomask' else 1
                    spatial_delta = spatial_delta + self.spatial_type_embed(spatial_type_ids.long().clamp(min=0, max=max_type))
                if mode == 'residual_color_desc_spatial' and spatial_has_mask is not None:
                    spatial_delta = spatial_delta * spatial_has_mask.to(spatial_delta.dtype).unsqueeze(-1)
                fused = fused + self.spatial_residual_gate * spatial_delta
                if mode == 'residual_color_desc_spatial_pair':
                    pair_input = torch.cat([part_feat, spatial_text_feat], dim=-1)
                    pair_delta = self.part_spatial_pair_adapter(pair_input)
                    fused = fused + self.part_spatial_pair_gate * pair_delta
            return F.normalize(fused, dim=-1)

        raise ValueError(f'Unknown fusion mode: {mode}')
