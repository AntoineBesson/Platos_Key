"""Real-weight checks. Skipped unless PKW_WEIGHTS=1 (needs network for weights; GPU recommended).

    PKW_WEIGHTS=1 uv run pytest -q tests/encoders/test_weights.py

DINOv3 is gated on Hugging Face: accept its license and run `huggingface-cli login` first.
"""

import os
import sys
from pathlib import Path

import pytest
import torch
from enc_fixtures import frames

pytestmark = pytest.mark.skipif(
    os.environ.get("PKW_WEIGHTS") != "1", reason="set PKW_WEIGHTS=1 to run real-weight tests"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DINO_WM = Path(__file__).resolve().parents[2] / "third_party" / "dino_wm"
EXPECTED_DIM = {"dinov2": 384, "dinov3": 768, "siglip2": 768, "vjepa2": 1024, "canvit": 1024}


def _dino_wm_encode(x_uint8: torch.Tensor) -> torch.Tensor:
    """DINO-WM's own encoder and transforms (img_transforms.py, visual_world_model.py)."""
    tv = pytest.importorskip("torchvision.transforms")
    if (DINO_WM / "models" / "dino.py").exists():
        sys.path.insert(0, str(DINO_WM))
        from models.dino import DinoV2Encoder  # type: ignore[import-not-found]

        enc = DinoV2Encoder("dinov2_vits14", "x_norm_patchtokens")
    else:  # same code, inlined (models/dino.py at DINO-WM main)
        torch.hub._validate_not_a_forked_repo = lambda a, b, c: True
        base = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")

        class _Enc(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base_model, self.patch_size = base, base.patch_size

            def forward(self, x):
                return self.base_model.forward_features(x)["x_norm_patchtokens"]

        enc = _Enc()
    enc = enc.eval().to(DEVICE)
    x = x_uint8.float() / 255.0
    x = tv.Compose([tv.Resize(224), tv.CenterCrop(224), tv.Normalize([0.5] * 3, [0.5] * 3)])(x)
    x = tv.Resize((224 // 16) * enc.patch_size)(x)
    with torch.no_grad():
        return enc(x.to(DEVICE))


def test_dinov2_matches_dino_wm_within_1e3():
    from pkw.encoders.dinov2 import DINOv2Encoder

    x = frames(b=4)
    ref = _dino_wm_encode(x)
    ours = DINOv2Encoder(device=DEVICE).encode(x, [-1])[-1].tokens
    assert ours.shape == (4, 14, 14, 384)
    err = (ours.reshape(4, 196, 384).to(ref.device) - ref).abs().max().item()
    assert err < 1e-3, err


@pytest.mark.parametrize("name", ["dinov2", "dinov3", "siglip2", "vjepa2", "canvit"])
def test_real_encoder_shapes_and_determinism(name):
    if name == "canvit":
        pytest.importorskip("canvit_pytorch", reason="canvit-pytorch needs Python >= 3.12")
    from pkw.encoders import build_encoder

    enc = build_encoder(name, device=DEVICE)
    x = frames(b=2)
    layers = [-1] if name == "canvit" else [-1, enc.depth // 2]
    a, b = enc.encode(x, layers), enc.encode(x, layers)
    assert enc.dim == EXPECTED_DIM[name]
    for L in layers:
        assert a[L].tokens.shape == (2, 14, 14, enc.dim)
        assert torch.equal(a[L].tokens, b[L].tokens)
    assert not enc.matcher.resized
