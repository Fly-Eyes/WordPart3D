"""CPU-only contract checks for the frozen v6.49 fusion mode."""

from __future__ import annotations

import torch

from model.fusion import PromptFusionModule


def main() -> None:
    torch.manual_seed(123)
    module = PromptFusionModule(dim=8, color_dim=4).eval()
    part = torch.randn(3, 8)
    color = torch.randn(3, 4)
    spatial = torch.randn(3, 8)
    description = torch.randn(3, 8)

    first = module(
        part,
        color_feat=color,
        desc_feat=description,
        spatial_text_feat=spatial,
        spatial_type_ids=torch.tensor([0, 1, 2]),
        spatial_has_mask=torch.tensor([0, 0, 0]),
        mode="residual_color_desc_spatial_notype",
    )
    second = module(
        part,
        color_feat=color,
        desc_feat=description,
        spatial_text_feat=spatial,
        spatial_type_ids=torch.tensor([2, 2, 2]),
        spatial_has_mask=torch.tensor([1, 1, 1]),
        mode="residual_color_desc_spatial_notype",
    )
    assert first.shape == (3, 8)
    assert torch.allclose(first.norm(dim=-1), torch.ones(3), atol=1e-6)
    assert torch.allclose(first, second, atol=0, rtol=0), (
        "notype mode must ignore spatial type IDs and spatial_has_mask"
    )

    zeros = torch.zeros_like(part)
    description_only = module(
        zeros,
        color_feat=torch.zeros_like(color),
        desc_feat=description,
        spatial_text_feat=zeros,
        mode="residual_color_desc_spatial_notype",
    )
    assert torch.isfinite(description_only).all()
    print("fusion_contract_ok")


if __name__ == "__main__":
    main()
