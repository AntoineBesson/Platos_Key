"""SigLIP 2 B/16 donor (Hugging Face transformers, fixed-resolution checkpoint).

The 224 px checkpoint gives a 14x14 grid natively. SigLIP has no CLS token (its pooled output
comes from an attention head), so ``cls`` is None. Preprocessing: mean 0.5, std 0.5.
``last_hidden_state`` includes SigLIP's post-layernorm.
"""

from __future__ import annotations

from torch import Tensor, nn

from pkw.encoders.base import HALF_MEAN, HALF_STD
from pkw.encoders.hf import HFViTEncoder


class SigLIP2Encoder(HFViTEncoder):
    model_id = "siglip2_vitb16"
    default_repo = "google/siglip2-base-patch16-224"
    mean = HALF_MEAN
    std = HALF_STD

    def _load(self, repo: str) -> nn.Module:
        from transformers import SiglipVisionModel

        return SiglipVisionModel.from_pretrained(repo)

    def _forward(self, x: Tensor):
        native = int(self.model.config.image_size)
        interp = tuple(x.shape[-2:]) != (native, native)
        o = self.model(pixel_values=x, output_hidden_states=True, interpolate_pos_encoding=interp)
        return o.last_hidden_state, o.hidden_states
