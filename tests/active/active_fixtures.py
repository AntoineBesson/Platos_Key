"""Tiny random-init CanViT and probe for offline S4 tests (no weights, CPU)."""

from __future__ import annotations

import pytest
import torch

GRID = (14, 14)


def tiny_encoder(**kw):
    pytest.importorskip("canvit_pytorch", reason="canvit-pytorch needs Python >= 3.12")
    from canvit_pytorch import CanViTConfig, CanViTForPretraining

    from pkw.encoders.canvit import CanViTEncoder

    torch.manual_seed(0)
    cfg = CanViTConfig(backbone_name="vits16", canvas_num_heads=2, canvas_head_dim=16)
    model = CanViTForPretraining(canvit_config=cfg, teacher_dim=24, teacher_patch_grid=14)
    kw.setdefault("glimpse_px", 32)  # 2 x 2 patches: fast on CPU
    return CanViTEncoder(model=model, grid=GRID, device="cpu", **kw)


def tiny_probe(dim: int, classes: int = 5):
    from canvit_pytorch import SegmentationProbe

    torch.manual_seed(1)
    probe = SegmentationProbe(embed_dim=dim, num_classes=classes, dropout=0.0, use_ln=True)
    torch.nn.init.normal_(probe.conv.weight, std=1.0)
    return probe.eval()


def frames(b=2, h=224, w=224, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (b, 3, h, w), dtype=torch.uint8, generator=g)
