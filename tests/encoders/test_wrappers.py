"""Offline tests for every wrapper on tiny random-init backbones (no weights needed)."""

import logging

import pytest
import torch
from enc_fixtures import (
    TinyHubDinov2,
    frames,
    tiny_canvit,
    tiny_dinov3,
    tiny_siglip2,
    tiny_vjepa2,
)

from pkw.types import Encoder, TokenGrid

GRID = (14, 14)


def _dinov2(**kw):
    from pkw.encoders.dinov2 import DINOv2Encoder

    torch.manual_seed(0)
    return DINOv2Encoder(model=TinyHubDinov2(), grid=GRID, device="cpu", **kw)


def _dinov3(**kw):
    from pkw.encoders.dinov3 import DINOv3Encoder

    return DINOv3Encoder(model=tiny_dinov3(), grid=GRID, device="cpu", **kw)


def _siglip2(**kw):
    from pkw.encoders.siglip2 import SigLIP2Encoder

    return SigLIP2Encoder(model=tiny_siglip2(), grid=GRID, device="cpu", **kw)


def _vjepa2(**kw):
    from pkw.encoders.vjepa2 import VJEPA2Encoder

    return VJEPA2Encoder(model=tiny_vjepa2(), grid=GRID, device="cpu", **kw)


def _canvit(**kw):
    pytest.importorskip("canvit_pytorch", reason="canvit-pytorch needs Python >= 3.12")
    from pkw.encoders.canvit import CanViTEncoder

    return CanViTEncoder(model=tiny_canvit(), grid=GRID, device="cpu", **kw)


# name -> (factory, layers to test, has cls)
CASES = {
    "dinov2": (_dinov2, [-1, 0, 2], True),
    "dinov3": (_dinov3, [-1, 0, 2], True),
    "siglip2": (_siglip2, [-1, 0, 2], False),
    "vjepa2": (_vjepa2, [-1, 0, 2], False),
    "canvit": (_canvit, [-1], False),
}


@pytest.fixture(params=sorted(CASES))
def case(request):
    factory, layers, has_cls = CASES[request.param]
    return request.param, factory(), layers, has_cls


def test_protocol(case):
    _, enc, _, _ = case
    assert isinstance(enc, Encoder)
    assert isinstance(enc.model_id, str) and enc.dim > 0


def test_shapes_dtype_grid(case):
    _, enc, layers, has_cls = case
    out = enc.encode(frames(b=2), layers)
    assert sorted(out) == sorted(layers)
    for L, g in out.items():
        assert isinstance(g, TokenGrid)
        assert g.tokens.shape == (2, *GRID, enc.dim)
        assert g.tokens.dtype == torch.float32
        assert g.layer == L and g.model_id == enc.model_id
        assert torch.isfinite(g.tokens).all()
        if has_cls:
            assert g.cls is not None and g.cls.shape == (2, enc.dim)
        elif g.cls is not None:
            assert g.cls.shape[0] == 2
    assert not enc.matcher.resized  # native grid matches the recipient grid


def test_deterministic(case):
    _, enc, layers, _ = case
    x = frames(b=2, seed=1)
    a, b = enc.encode(x, layers), enc.encode(x, layers)
    for L in layers:
        assert torch.equal(a[L].tokens, b[L].tokens)


def test_batch_independent(case):
    _, enc, layers, _ = case
    x = frames(b=3, seed=2)
    full = enc.encode(x, layers)
    one = enc.encode(x[1:2], layers)
    for L in layers:
        assert torch.allclose(full[L].tokens[1:2], one[L].tokens, atol=1e-5)


def test_non_square_frames_land_on_recipient_grid(case):
    _, enc, layers, _ = case
    out = enc.encode(frames(b=1, h=240, w=320), layers)
    assert out[layers[0]].tokens.shape[1:3] == GRID


def test_rejects_float_frames_and_bad_layers(case):
    _, enc, _, _ = case
    with pytest.raises(TypeError):
        enc.encode(torch.zeros(1, 3, 224, 224), [-1])
    with pytest.raises(ValueError):
        enc.encode(frames(b=1), [999])


def test_intermediate_layers_differ_from_final():
    for name in ("dinov2", "dinov3", "siglip2", "vjepa2"):
        enc = CASES[name][0]()
        out = enc.encode(frames(b=1), [-1, 0])
        assert not torch.allclose(out[-1].tokens, out[0].tokens), name


# -- recipient: DINOv2 reproduces DINO-WM's encoding path -------------------------------------


def _dino_wm_reference(model, x_uint8):
    """DINO-WM: /255, Resize(224), CenterCrop(224), Normalize(.5), Resize(196), forward."""
    tv = pytest.importorskip("torchvision.transforms")
    x = x_uint8.float() / 255.0
    x = tv.Compose([tv.Resize(224), tv.CenterCrop(224), tv.Normalize([0.5] * 3, [0.5] * 3)])(x)
    side = 224 // 16
    x = tv.Resize(side * model.patch_size)(x)
    return model.forward_features(x)["x_norm_patchtokens"]


@pytest.mark.parametrize("hw", [(224, 224), (240, 320)])
def test_dinov2_final_layer_matches_dino_wm_path(hw):
    enc = _dinov2()
    x = frames(b=2, h=hw[0], w=hw[1])
    ref = _dino_wm_reference(enc.model, x)
    ours = enc.encode(x, [-1])[-1].tokens
    assert ours.shape == (2, 14, 14, enc.dim)
    assert (ours.reshape(2, 196, -1) - ref).abs().max() < 1e-5


def test_dinov2_intermediate_layer_is_raw_block_output():
    enc = _dinov2()
    x = frames(b=1)
    pre = enc.preprocess(x)
    captured = {}
    h = enc.model.blocks[1].register_forward_hook(lambda m, i, o: captured.setdefault("o", o))
    enc.model.forward_features(pre)
    h.remove()
    got = enc.encode(x, [1])[1]
    assert torch.equal(got.tokens.reshape(1, 196, -1), captured["o"][:, 1:])
    assert torch.equal(got.cls, captured["o"][:, 0])


def test_dinov2_drops_registers():
    from pkw.encoders.dinov2 import DINOv2Encoder

    torch.manual_seed(0)
    enc = DINOv2Encoder(model=TinyHubDinov2(num_register_tokens=4), grid=GRID, device="cpu")
    out = enc.encode(frames(b=1), [-1, 0])
    assert out[0].tokens.shape == (1, 14, 14, enc.dim)


# -- donor specifics ------------------------------------------------------------------------


def test_dinov3_drops_cls_and_registers():
    enc = _dinov3()
    x = frames(b=1)
    o = enc.model(pixel_values=enc.preprocess(x), output_hidden_states=True)
    got = enc.encode(x, [-1, 1])
    assert torch.allclose(got[-1].tokens.reshape(1, 196, -1), o.last_hidden_state[:, 5:])
    assert torch.allclose(got[-1].cls, o.last_hidden_state[:, 0])
    assert torch.allclose(got[1].tokens.reshape(1, 196, -1), o.hidden_states[2][:, 5:])


def test_vjepa2_uses_static_two_frame_clip():
    enc = _vjepa2()
    x = frames(b=1)
    pre = enc.preprocess(x)
    clip = torch.stack([pre, pre], dim=1)
    o = enc.model(pixel_values_videos=clip, skip_predictor=True)
    got = enc.encode(x, [-1])[-1]
    assert torch.allclose(got.tokens.reshape(1, 196, -1), o.last_hidden_state, atol=1e-6)


def test_mismatched_input_size_resizes_grid_with_warning(caplog):
    with caplog.at_level(logging.WARNING):
        enc = _siglip2(input_size=256)  # 16x16 native grid
        out = enc.encode(frames(b=1), [-1])
    assert enc.native_grid == (16, 16) and enc.matcher.resized
    assert out[-1].tokens.shape == (1, 14, 14, enc.dim)
    assert "bilinearly resizing" in caplog.text


def test_canvit_teacher_readout_and_state():
    enc = _canvit(readout="teacher")
    out = enc.encode(frames(b=2), [-1])[-1]
    assert out.tokens.shape == (2, 14, 14, 24) and out.cls.shape == (2, 24)
    from canvit_pytorch import Viewpoint

    scene = enc.preprocess(frames(b=1))
    s0 = enc.init_state(1)
    with torch.no_grad():
        s1 = enc.step(scene, s0, Viewpoint.full_scene(batch_size=1, device=None)).state
    assert s1.canvas.shape == s0.canvas.shape and not torch.equal(s1.canvas, s0.canvas)


def test_build_encoder_registry():
    from pkw.encoders import ENCODERS, build_encoder

    assert set(ENCODERS) == {"dinov2", "dinov3", "siglip2", "vjepa2", "canvit"}
    enc = build_encoder("siglip2", model=tiny_siglip2(), grid=GRID, device="cpu")
    assert enc.model_id == "siglip2_vitb16"
    with pytest.raises(KeyError):
        build_encoder("nope")


def test_vjepa2_rope_grid_follows_the_input_not_the_checkpoint_crop():
    """Audit BUG-01: the 256 px checkpoint hard-codes a 16-token RoPE row; at 224 px the wrapper
    must give the same tokens as a model configured for 224 px (same weights)."""
    from pkw.encoders.vjepa2 import VJEPA2Encoder

    m256 = tiny_vjepa2(crop_size=256)
    m224 = tiny_vjepa2(crop_size=224)
    m224.load_state_dict(m256.state_dict())
    rope = [m for m in m256.modules() if hasattr(m, "get_position_ids")]
    assert rope and all(m.grid_size == 16 for m in rope)
    e256 = VJEPA2Encoder(model=m256, grid=GRID, device="cpu")
    e224 = VJEPA2Encoder(model=m224, grid=GRID, device="cpu")
    assert e256.rope_grid == GRID[0] and all(m.grid_size == GRID[0] for m in rope)
    x = frames(2)
    a, b = e256.encode(x, [-1])[-1].tokens, e224.encode(x, [-1])[-1].tokens
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    # Row 1, column 0 must sit at RoPE (h=1, w=0), not (h=0, w=14).
    _, h, w = rope[0].get_position_ids(torch.zeros(1, GRID[0] * GRID[1], 8))
    assert (int(h[GRID[1]]), int(w[GRID[1]])) == (1, 0)
