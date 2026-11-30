"""Encoder wrappers (session S1). Each returns dict[layer, TokenGrid] on the recipient patch grid.

See ``pkw.encoders.base`` for the layer and grid conventions.
"""

from __future__ import annotations

from pkw.encoders.base import recipient_grid

ENCODERS = {
    "dinov2": ("pkw.encoders.dinov2", "DINOv2Encoder"),
    "dinov3": ("pkw.encoders.dinov3", "DINOv3Encoder"),
    "siglip2": ("pkw.encoders.siglip2", "SigLIP2Encoder"),
    "vjepa2": ("pkw.encoders.vjepa2", "VJEPA2Encoder"),
    "canvit": ("pkw.encoders.canvit", "CanViTEncoder"),
}


def build_encoder(name: str, **kwargs):
    """Build an encoder by short name: dinov2, dinov3, siglip2, vjepa2 or canvit."""
    import importlib

    if name not in ENCODERS:
        raise KeyError(f"unknown encoder {name!r}; choose from {sorted(ENCODERS)}")
    module, cls = ENCODERS[name]
    return getattr(importlib.import_module(module), cls)(**kwargs)


__all__ = ["ENCODERS", "build_encoder", "recipient_grid"]
