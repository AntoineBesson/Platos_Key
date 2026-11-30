"""V-JEPA 2 ViT-L donor (Hugging Face transformers), encoder only.

V-JEPA 2 encodes 2-frame tubelets. Each frame is duplicated into a static 2-frame clip (logged
choice, docs/HANDOFF.md E1), which gives one temporal slice of 14x14 tokens at 224 px (patch 16).
V-JEPA 2 uses RoPE, so 224 px runs without position-embedding interpolation; its native
pretraining crop is 256 px. No CLS token. Preprocessing: ImageNet mean and std.
"""

from __future__ import annotations

import logging

from torch import Tensor, nn

from pkw.encoders.base import IMAGENET_MEAN, IMAGENET_STD
from pkw.encoders.hf import HFViTEncoder

log = logging.getLogger(__name__)


class VJEPA2Encoder(HFViTEncoder):
    model_id = "vjepa2_vitl16"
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

    def _load(self, repo: str) -> nn.Module:
        from transformers import VJEPA2Model

        return VJEPA2Model.from_pretrained(repo)

    def _forward(self, x: Tensor):
        clip = x.unsqueeze(1).expand(-1, self.clip_frames, -1, -1, -1).contiguous()
        o = self.model(pixel_values_videos=clip, skip_predictor=True, output_hidden_states=True)
        return o.last_hidden_state, o.hidden_states
