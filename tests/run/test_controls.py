"""Controls after review: noise calibration maps, low-res native view, extra donors."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from pkw.metrics import relative_residual
from pkw.run.controls import (
    LowResEncoder,
    NoiseMap,
    is_native_view,
    model_id,
    parse_noise,
    with_references,
)
from pkw.run.maps import cache_file, get_map, map_path


def _write(root, donor, layer, env, split, tokens, ids):
    p = cache_file(donor, layer, env, split, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    save_file({"tokens": tokens.half().contiguous(), "frame_ids": ids}, str(p))


@pytest.fixture
def caches(tmp_path):
    """Recipient (d = 8) and a noisy linear donor (d = 12), 4 x 4 grid; the ridge map from the
    donor then has a known, nonzero val residual with structured (anisotropic) error."""
    g = torch.Generator().manual_seed(0)
    A = torch.randn(8, 12, generator=g)
    for split, n in (("fit", 200), ("val", 80)):
        Y = torch.randn(n, 4, 4, 8, generator=g) * torch.linspace(2.0, 0.5, 8)
        X = Y @ A + 0.8 * torch.randn(n, 4, 4, 12, generator=g)
        ids = torch.stack([torch.arange(n), torch.zeros(n, dtype=torch.long)], 1)
        _write(tmp_path / "cache", "dinov3", -1, "pusht", split, X, ids)
        _write(tmp_path / "cache", "dinov2", -1, "pusht", split, Y, ids)
    return tmp_path


def _get(caches, donor, name):
    return get_map("pusht", donor, -1, name, cache_root=caches / "cache", maps_root=caches / "maps")


def test_parse_noise_names():
    assert parse_noise("noise_iso+dinov3+ridge") == {
        "kind": "iso",
        "donor": "dinov3",
        "map": "ridge",
        "layer": -1,
    }
    assert parse_noise("noise_cov+siglip2+pca_procrustes+L6")["layer"] == 6
    assert parse_noise("ridge") is None
    assert with_references([("dinov2", -1, "noise_cov+dinov3+ridge")]) == [
        ("dinov3", -1, "ridge"),
        ("dinov2", -1, "noise_cov+dinov3+ridge"),
    ]


@pytest.mark.parametrize("kind", ["iso", "cov"])
def test_noise_map_matches_reference_residual(caches, kind):
    _, ref = _get(caches, "dinov3", "ridge")
    target = ref["geometry"]["val_residual"]
    assert 0.1 < target < 0.9  # the fixture makes a real, partial map
    m, meta = _get(caches, "dinov2", f"noise_{kind}+dinov3+ridge")
    # Known answer: the native tokens plus the noise sit at the reference's relative residual.
    assert meta["geometry"]["val_residual"] == pytest.approx(target, rel=0.05)
    assert map_path("pusht", "dinov2", -1, f"noise_{kind}+dinov3+ridge", caches / "maps").exists()
    m2, _ = _get(caches, "dinov2", f"noise_{kind}+dinov3+ridge")  # reloads as a NoiseMap
    x = torch.randn(3, 4, 4, 8)
    assert torch.equal(m(x), m2(x))


def test_cov_noise_has_the_residual_covariance(caches):
    from pkw.run.maps import _apply, load_split_pairs

    ref, _ = _get(caches, "dinov3", "ridge")
    m, _ = _get(caches, "dinov2", "noise_cov+dinov3+ridge")
    Xv, Yv, _ = load_split_pairs("dinov3", -1, "pusht", "val", caches / "cache")
    R = Yv.double() - _apply(ref, Xv).double()
    y = torch.zeros(400, 4, 4, 8) + torch.randn(400, 1, 1, 1)  # distinct frames, distinct seeds
    E = (m(y) - y).reshape(-1, 8).double()
    C_ref, C = torch.cov(R.T), torch.cov(E.T)
    assert (C - C_ref).norm() / C_ref.norm() < 0.1
    # iso noise has the same total power but no structure
    iso, _ = _get(caches, "dinov2", "noise_iso+dinov3+ridge")
    Ei = (iso(y) - y).reshape(-1, 8).double()
    ev = torch.linalg.eigvalsh(torch.cov(Ei.T))
    assert ev.max() / ev.min() < 1.5


def test_noise_is_a_function_of_the_frame():
    m = NoiseMap("iso")
    m.L, m.mean = torch.eye(4) * 0.5, torch.zeros(4)
    a, b = torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4)
    one = m(torch.cat([a, b]))
    assert torch.equal(one[:1], m(a)) and torch.equal(one[1:], m(b))  # batch independent
    assert torch.equal(m(a), m(a))  # deterministic
    assert not torch.equal(m(a) - a, m(b) - b)  # different frames, different draws
    assert relative_residual(m(a), a) > 0


class _Rec:
    model_id, dim, grid, depth = "dinov2_vits14", 8, (14, 14), 2

    def encode(self, frames, layers):
        self.seen = frames
        return {-1: frames}


def test_low_res_view_degrades_then_restores_size():
    g = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 256, (2, 3, 224, 224), generator=g, dtype=torch.uint8)
    enc = LowResEncoder(_Rec(), 128)
    enc.encode(frames, [-1])
    seen = enc.inner.seen
    assert seen.shape == frames.shape and seen.dtype == torch.uint8
    assert not torch.equal(seen, frames)  # high frequencies are gone
    # a constant frame survives unchanged
    flat = torch.full((1, 3, 224, 224), 77, dtype=torch.uint8)
    assert torch.equal(LowResEncoder.degrade(flat, 128), flat)
    assert enc.model_id == model_id("dinov2_lr128") == "dinov2_vits14_lr128"


def test_native_view_donors_take_the_identity_map(tmp_path):
    assert is_native_view("dinov2") and is_native_view("dinov2_lr128")
    assert not is_native_view("dinov2_b")
    m, meta = get_map("pusht", "dinov2_lr128", -1, "identity", maps_root=tmp_path)
    x = torch.randn(2, 3)
    assert torch.equal(m(x), x) and meta["donor"] == "dinov2_lr128"
    with pytest.raises(ValueError):
        get_map("pusht", "dinov2_b", -1, "identity", maps_root=tmp_path)
    assert model_id("dinov2_b") == "dinov2_vitb14"


def test_prep_caches_only_what_missing_maps_need(caches):
    from pkw.run.controls import cache_pairs

    maps = caches / "maps"
    t = [
        ("dinov3", -1, "ridge"),
        ("dinov2", -1, "noise_cov+siglip2+ridge"),
        ("dinov2", -1, "noise_iso+dinov3+ridge"),
        ("dinov2_lr128", -1, "identity"),
    ]
    assert cache_pairs("pusht", t, maps) == [("dinov2", -1), ("dinov3", -1), ("siglip2", -1)]
    _get(caches, "dinov3", "ridge")  # now fitted: its cache is no longer needed
    assert cache_pairs("pusht", t, maps) == [("dinov2", -1), ("siglip2", -1)]


def test_cross_domain_maps_are_saved_per_task_and_loaded_by_name(tmp_path):
    """Known answer: an ADE20K-like source where Y = X R exactly; the saved @ade20k map
    recovers R and loads in any task under its own name."""
    from pkw.align.controls import random_semi_orthogonal
    from pkw.run import xdomain
    from pkw.types import TokenGrid

    R = random_semi_orthogonal(12, 8, seed=3).float()

    class Images:
        def __len__(self):
            return 40

        def load(self, idx):
            g = torch.Generator().manual_seed(sum(idx))
            return torch.randn(len(idx), 4, 4, 12, generator=g), None

    class Enc:
        def __init__(self, W):
            self.W = W

        def encode(self, x, layers):
            return {-1: TokenGrid(x @ self.W, None, "m", -1)}

    fitted = xdomain.fit_xdomain(
        Enc(R), {"dinov3": Enc(torch.eye(12))}, ["ridge"], Images(), n_fit=20, n_val=10
    )
    lm, meta = fitted[("dinov3", "ridge")]
    assert meta["geometry_ade20k"]["val_residual"] < 1e-3
    xdomain.save(
        fitted, ["pusht", "wall"], maps_root=tmp_path / "maps", cache_root=tmp_path / "cache"
    )
    for task in ("pusht", "wall"):
        m, meta2 = get_map(task, "dinov3", -1, "ridge@ade20k", maps_root=tmp_path / "maps")
        assert meta2["env"] == task and meta2["geometry"] is None  # no task cache here
        x = torch.randn(3, 12)
        assert torch.allclose(m(x), x @ R, atol=1e-3)
    with pytest.raises(FileNotFoundError, match="xdomain"):
        get_map("pusht", "siglip2", -1, "procrustes@ade20k", maps_root=tmp_path / "maps")
