"""V-JEPA 2 ViT-L donor (Hugging Face transformers), encoder only.

V-JEPA 2 encodes 2-frame tubelets. Each frame is duplicated into a static 2-frame clip (logged
choice, docs/HANDOFF.md E1), which gives one temporal slice of 14x14 tokens at 224 px (patch 16).
V-JEPA 2 uses RoPE, so 224 px runs without position-embedding interpolation; its native
pretraining crop is 256 px. No CLS token. Preprocessing: ImageNet mean and std.

RoPE grid (audit BUG-01, 17 Dec 2026): Hugging Face's ``VJEPA2RopeAttention`` turns a token index
into (frame, row, column) with ``grid_size = config.crop_size // patch_size``, a constant set at
load time (16 for the 256 px checkpoint), not from the input. At 224 px (14 x 14 tokens) that
puts 182 of 196 tokens at the wrong (row, column), silently. The S5 V-JEPA 2 runs had this bug.
``__init__`` now sets every attention layer's ``grid_size`` (and ``config.crop_size``) to the
input grid, so token i at (r, c) gets RoPE position (r, c) as the model was trained.
"""

from __future__ import annotations

import logging

from torch import Tensor, nn

from pkw.encoders.base import IMAGENET_MEAN, IMAGENET_STD
from pkw.encoders.hf import HFViTEncoder

log = logging.getLogger(__name__)


class VJEPA2Encoder(HFViTEncoder):
    model_id = "vjepa2_vitl16_r14"  # _r14: RoPE grid fixed (BUG-01); S5 used vjepa2_vitl16
    default_repo = "facebook/vjepa2-vitl-fpc64-256"
    mean = IMAGENET_MEAN
    std = IMAGENET_STD
    clip_frames = 2

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tubelet = int(getattr(self.model.config, "tubelet_size", 2))
        if tubelet != self.clip_frames:
            raise ValueError(f"expected tubelet_size {self.clip_frames}, got {tubelet}")
        log.info("vjepa2: each frame is duplicated into a static %d-frame clip", self.clip_frames)
        self._set_rope_grid()

    def _set_rope_grid(self) -> None:
        gh, gw = self.native_grid
        if gh != gw:
            raise ValueError(f"V-JEPA 2's RoPE assumes a square token grid, got {gh}x{gw}")
        n = 0
        for mod in self.model.modules():
            if hasattr(mod, "grid_size") and hasattr(mod, "get_position_ids"):
                mod.grid_size = gh
                n += 1
        if n == 0:
            raise RuntimeError("no V-JEPA 2 RoPE attention layer found; transformers changed?")
        self.model.config.crop_size = gh * self.patch_size
        self.rope_grid = gh

    def _load(self, repo: str) -> nn.Module:
        from transformers import VJEPA2Model

        return VJEPA2Model.from_pretrained(repo)

    def _forward(self, x: Tensor):
        clip = x.unsqueeze(1).expand(-1, self.clip_frames, -1, -1, -1).contiguous()
        o = self.model(pixel_values_videos=clip, skip_predictor=True, output_hidden_states=True)
        return o.last_hidden_state, o.hidden_states
