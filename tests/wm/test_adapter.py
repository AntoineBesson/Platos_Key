"""S3 adapter tests on CPU with tiny random-init modules (no checkpoint, no weights)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from torchvision import transforms

from pkw.encoders.dinov2 import DINOv2Encoder
from pkw.wm.adapter import (
    DinoWM,
    IdentityMap,
    SwappedEncoder,
    _FixedTokens,
    swap_encoder,
    to_uint8_frames,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "encoders"))
from enc_fixtures import TinyHubDinov2  # noqa: E402

DINO_WM = Path(__file__).resolve().parents[2] / "third_party" / "dino_wm"
NORM = transforms.Normalize([0.5] * 3, [0.5] * 3)


def frames(b=2, hw=224, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (b, 3, hw, hw), generator=g, dtype=torch.uint8)


def dino_wm_input(f):
    """What DINO-WM's planner hands to encode_obs: default_transform of frames / 255."""
    return transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), NORM])(
        f.float() / 255.0
    )


class TinyDinoWMEncoder(nn.Module):
    """Same interface as DINO-WM's models.dino.DinoV2Encoder, around a tiny backbone."""

    def __init__(self, base):
        super().__init__()
        self.base_model, self.name = base, "dinov2_tiny"
        self.emb_dim, self.patch_size, self.latent_ndim = base.num_features, base.patch_size, 2

    def forward(self, x):
        return self.base_model.forward_features(x)["x_norm_patchtokens"]


def test_to_uint8_inverts_dino_wm_normalization():
    f = frames()
    assert torch.equal(to_uint8_frames(dino_wm_input(f)), f)


def test_identity_swap_matches_native_dino_wm_path():
    torch.manual_seed(0)
    tiny = TinyHubDinov2(dim=24)
    native = TinyDinoWMEncoder(tiny).eval()
    x = dino_wm_input(frames())
    z_native = native(transforms.Resize(196)(x))  # VWorldModel.encode_obs: Resize(196), encoder
    sw = SwappedEncoder(DINOv2Encoder(model=tiny, device="cpu"), IdentityMap(), emb_dim=24)
    z_swap = sw(x)  # swap_encoder makes encoder_transform the identity
    assert z_swap.shape == z_native.shape == (2, 196, 24)
    assert (z_swap - z_native).abs().max().item() < 1e-5


def test_swapped_encoder_applies_map_and_checks_dims():
    torch.manual_seed(0)
    tiny = TinyHubDinov2(dim=24)
    enc = DINOv2Encoder(model=tiny, device="cpu")

    class Double(IdentityMap):
        name = "double"

        def __call__(self, X):
            return 2 * X

    x = dino_wm_input(frames())
    a = SwappedEncoder(enc, IdentityMap(), emb_dim=24)(x)
    b = SwappedEncoder(enc, Double(), emb_dim=24)(x)
    assert torch.allclose(b, 2 * a)
    with pytest.raises(ValueError, match="dim"):
        SwappedEncoder(enc, IdentityMap(), emb_dim=384)(x)


def test_swap_encoder_restores():
    class WM(nn.Module):
        pass

    wm = WM()
    wm.encoder = nn.Identity()
    wm.encoder_transform = transforms.Compose([transforms.Resize(196)])  # as in VWorldModel
    new = _FixedTokens(torch.zeros(1))
    with swap_encoder(wm, new):
        assert wm.encoder is new and wm.encoder_transform(5) == 5
    assert isinstance(wm.encoder, nn.Identity)
    assert isinstance(wm.encoder_transform, transforms.Compose)


@pytest.fixture
def tiny_vwm():
    """A real DINO-WM VWorldModel (from the submodule) with tiny parts, PushT layout."""
    if not (DINO_WM / "models" / "visual_world_model.py").exists():
        pytest.skip("third_party/dino_wm submodule not checked out")
    pytest.importorskip("einops")
    sys.path.insert(0, str(DINO_WM))
    try:
        import models.vit as vit
        from models.proprio import ProprioceptiveEmbedding
        from models.visual_world_model import VWorldModel
        from models.vit import ViTPredictor
    finally:
        sys.path.remove(str(DINO_WM))
    orig_mask = vit.generate_mask_matrix

    class _CpuMask:  # vit.Attention moves its causal mask to "cuda" in __init__
        def __init__(self, m):
            self.m = m

        def to(self, *_):
            return self.m

    vit.generate_mask_matrix = lambda n, w: _CpuMask(orig_mask(n, w))
    torch.manual_seed(0)
    d, pe, ae = 24, 4, 4
    enc = TinyDinoWMEncoder(TinyHubDinov2(dim=d))
    wm = VWorldModel(
        image_size=224,
        num_hist=3,
        num_pred=1,
        encoder=enc,
        proprio_encoder=ProprioceptiveEmbedding(num_frames=1, in_chans=4, emb_dim=pe),
        action_encoder=ProprioceptiveEmbedding(num_frames=1, in_chans=10, emb_dim=ae),
        decoder=None,
        predictor=ViTPredictor(
            num_patches=196,
            num_frames=3,
            dim=d + pe + ae,
            depth=1,
            heads=2,
            mlp_dim=16,
            pool="mean",
        ),
        proprio_dim=pe,
        action_dim=ae,
        concat_dim=1,
        num_action_repeat=1,
        num_proprio_repeat=1,
        train_encoder=False,
        train_predictor=False,
        train_decoder=False,
    )
    vit.generate_mask_matrix = orig_mask
    cfg = type("Cfg", (), {"num_hist": 3, "frameskip": 5})()
    return DinoWM(wm, cfg, device="cpu"), d


def test_encode_native_and_rollout_match_dino_wm(tiny_vwm):
    dwm, d = tiny_vwm
    f = frames(b=2)
    z0 = dwm.encode_native(f)
    assert z0.tokens.shape == (2, 14, 14, d)
    proprio = torch.randn(2, 4)
    acts = torch.randn(2, 4, 10)
    obs = {"visual": dino_wm_input(f).unsqueeze(1), "proprio": proprio.unsqueeze(1)}
    with torch.no_grad():
        z_ref, _ = dwm.wm.rollout(obs, acts)
    grids = dwm.rollout(z0, acts, proprio0=proprio)
    assert len(grids) == z_ref["visual"].shape[1] == 5
    for t, g in enumerate(grids):
        ref = z_ref["visual"][:, t].reshape(2, 14, 14, d)
        assert (g.tokens - ref).abs().max().item() < 1e-5


def test_identity_swap_in_vworldmodel_gives_native_latents(tiny_vwm):
    dwm, d = tiny_vwm
    obs = {"visual": dino_wm_input(frames(b=2)).unsqueeze(1), "proprio": torch.randn(2, 1, 4)}
    with torch.no_grad():
        native = dwm.wm.encode_obs(obs)["visual"]
        sw = SwappedEncoder(
            DINOv2Encoder(model=dwm.wm.encoder.base_model, device="cpu"), IdentityMap(), emb_dim=d
        )
        with swap_encoder(dwm.wm, sw):
            swapped = dwm.wm.encode_obs(obs)["visual"]
    assert (native - swapped).abs().max().item() < 1e-5


def test_chunked_predictor_attention_is_the_same_function(tiny_vwm):
    dwm, d = tiny_vwm
    sys.path.insert(0, str(DINO_WM))
    try:
        import models.vit as vit

        from pkw.wm.dinowm import _chunk_predictor_attention
    finally:
        sys.path.remove(str(DINO_WM))
    torch.manual_seed(1)
    x = torch.randn(10, 3 * 196, d + 8)
    attn = dwm.wm.predictor.transformer.layers[0][0]
    with torch.no_grad():
        ref = attn(x)
        orig = vit.Attention.forward
        try:
            _chunk_predictor_attention(chunk=3)
            assert vit.Attention.forward is not orig
            out = attn(x)
        finally:
            vit.Attention.forward = orig
    assert torch.allclose(out, ref, atol=1e-5)


def test_dedup_encoder_encodes_identical_batches_once():
    from pkw.wm.adapter import DedupEncoder

    calls = []

    class Enc(nn.Module):
        name, emb_dim, patch_size = "dino_fake", 4, 14

        def forward(self, x):
            calls.append(x.shape[0])
            return x.flatten(1)[:, :4].unsqueeze(1).repeat(1, 3, 1)

    enc = DedupEncoder(Enc())
    assert enc.name == "dino_fake" and enc.emb_dim == 4
    x = torch.randn(1, 3, 2, 2).repeat(5, 1, 1, 1)
    out = enc(x)
    assert calls == [1] and out.shape == (5, 3, 4)
    assert torch.equal(out, Enc()(x))
    y = torch.randn(5, 3, 2, 2)
    assert torch.equal(enc(y), Enc()(y)) and calls[-2] == 5
