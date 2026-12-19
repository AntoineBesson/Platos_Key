"""Tiny random-init backbones for offline encoder tests (no weights, CPU, seconds)."""

from __future__ import annotations

import torch
from torch import nn


class TinyHubDinov2(nn.Module):
    """Mimics the torch.hub DINOv2 interface DINO-WM uses: forward_features, blocks, norm."""

    def __init__(self, dim=24, depth=3, patch_size=14, num_register_tokens=0, max_side=16):
        super().__init__()
        self.patch_size = patch_size
        self.num_features = self.embed_dim = dim
        self.num_register_tokens = num_register_tokens
        self.patch_embed = nn.Conv2d(3, dim, patch_size, patch_size)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.register_tokens = nn.Parameter(torch.randn(1, max(num_register_tokens, 1), dim))
        self.pos = nn.Parameter(torch.randn(1, max_side * max_side, dim) * 0.1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU()) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(dim)

    def forward_features(self, x):
        p = self.patch_embed(x).flatten(2).transpose(1, 2)
        p = p + self.pos[:, : p.shape[1]]
        b = x.shape[0]
        prefix = [self.cls_token.expand(b, -1, -1)]
        if self.num_register_tokens:
            prefix.append(self.register_tokens[:, : self.num_register_tokens].expand(b, -1, -1))
        h = torch.cat([*prefix, p], dim=1)
        for blk in self.blocks:
            h = h + blk(h)
        n = self.norm(h)
        k = 1 + self.num_register_tokens
        return {"x_norm_clstoken": n[:, 0], "x_norm_patchtokens": n[:, k:], "x_prenorm": h}


def tiny_dinov3():
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    torch.manual_seed(0)
    cfg = DINOv3ViTConfig(
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        intermediate_size=64,
        patch_size=16,
        num_register_tokens=4,
        image_size=224,
    )
    return DINOv3ViTModel(cfg)


def tiny_siglip2():
    from transformers import SiglipVisionConfig, SiglipVisionModel

    torch.manual_seed(0)
    cfg = SiglipVisionConfig(
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        intermediate_size=64,
        patch_size=16,
        image_size=224,
    )
    return SiglipVisionModel(cfg)


def tiny_vjepa2(crop_size: int = 224):
    from transformers import VJEPA2Config, VJEPA2Model

    torch.manual_seed(0)
    cfg = VJEPA2Config(
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        mlp_ratio=2.0,
        patch_size=16,
        tubelet_size=2,
        crop_size=crop_size,
        frames_per_clip=2,
        pred_hidden_size=32,
        pred_num_hidden_layers=1,
        pred_num_attention_heads=2,
    )
    return VJEPA2Model(cfg)


def tiny_canvit():
    from canvit_pytorch import CanViTConfig, CanViTForPretraining

    torch.manual_seed(0)
    cfg = CanViTConfig(backbone_name="vits16", canvas_num_heads=2, canvas_head_dim=16)
    return CanViTForPretraining(canvit_config=cfg, teacher_dim=24, teacher_patch_grid=14)


def frames(b=2, h=224, w=224, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (b, 3, h, w), dtype=torch.uint8, generator=g)
