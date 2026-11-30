"""DINOv3 ViT-B/16 donor (Hugging Face transformers). Patch 16, 224 px gives a 14x14 grid.

Token layout: [CLS, 4 registers, patches]. Registers are dropped; CLS is returned in ``cls``.
Preprocessing: ImageNet mean and std.
"""

from __future__ import annotations

from torch import Tensor, nn

from pkw.encoders.base import IMAGENET_MEAN, IMAGENET_STD
from pkw.encoders.hf import HFViTEncoder


class DINOv3Encoder(HFViTEncoder):
    model_id = "dinov3_vitb16"
    default_repo = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    mean = IMAGENET_MEAN
    std = IMAGENET_STD

    def _load(self, repo: str) -> nn.Module:
        from transformers import AutoModel

        return AutoModel.from_pretrained(repo)

    @property
    def n_prefix(self) -> int:
        return 1 + int(getattr(self.model.config, "num_register_tokens", 0))

    def _forward(self, x: Tensor):
        o = self.model(pixel_values=x, output_hidden_states=True)
        return o.last_hidden_state, o.hidden_states

    def _split(self, h: Tensor):
        return h[:, 0], h[:, self.n_prefix :]
