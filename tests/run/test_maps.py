"""Map fitting from feature caches: known answer on synthetic caches, val-only selection."""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from pkw.align.controls import random_semi_orthogonal
from pkw.run.maps import cache_file, get_map, load_split_pairs, map_path


def _write(root, donor, layer, env, split, tokens, ids):
    p = cache_file(donor, layer, env, split, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    save_file({"tokens": tokens.half().contiguous(), "frame_ids": ids}, str(p))


@pytest.fixture
def caches(tmp_path):
    """Donor (d_s = 12) and recipient (d_t = 8) caches with Y = s X R + b, 4 x 4 grid."""
    g = torch.Generator().manual_seed(0)
    R = random_semi_orthogonal(12, 8, seed=5).float()
    spec = torch.linspace(2.0, 0.5, 12)  # anisotropic donor
    for split, n in (("fit", 60), ("val", 20)):
        X = torch.randn(n, 4, 4, 12, generator=g) * spec
        Y = 1.5 * X @ R + 0.3
        ids = torch.stack([torch.arange(n), torch.zeros(n, dtype=torch.long)], 1)
        _write(tmp_path / "cache", "dinov3", -1, "pusht", split, X, ids)
        _write(tmp_path / "cache", "dinov2", -1, "pusht", split, Y, ids)
    return tmp_path


def _get(caches, name, **kw):
    return get_map(
        "pusht", "dinov3", -1, name, cache_root=caches / "cache", maps_root=caches / "maps", **kw
    )


def test_pairs_are_aligned_token_rows(caches):
    X, Y, (n, tpf) = load_split_pairs("dinov3", -1, "pusht", "val", caches / "cache")
    assert X.shape == (20 * 16, 12) and Y.shape == (20 * 16, 8) and (n, tpf) == (20, 16)


def test_ridge_recovers_affine_map_and_is_saved(caches):
    m, meta = _get(caches, "ridge")
    assert meta["alpha"] == min(
        meta["val_residual_by_alpha"], key=meta["val_residual_by_alpha"].get
    )
    assert meta["geometry"]["val_residual"] < 1e-2  # fp16 cache rounding only
    assert meta["geometry"]["retrieval_top1"] == 1.0
    assert meta["geometry"]["retrieval_gallery"] == 20
    assert map_path("pusht", "dinov3", -1, "ridge", caches / "maps").exists()
    m2, meta2 = _get(caches, "ridge")  # loaded, not refitted
    x = torch.randn(5, 12)
    assert torch.allclose(m(x), m2(x)) and meta2 == meta


def test_floors_score_worse_than_procrustes(caches):
    _, real = _get(caches, "procrustes")
    _, rnd = _get(caches, "random_orthogonal")
    _, shuf = _get(caches, "shuffled_procrustes")
    assert real["geometry"]["val_residual"] < 0.5
    assert rnd["geometry"]["val_residual"] > 0.9
    assert shuf["geometry"]["val_residual"] > 0.9
    assert shuf["tokens_per_frame"] == 16


def test_pca_k_is_chosen_on_val(caches):
    _, meta = _get(caches, "pca_procrustes", ks=(2, 4, 8))
    assert set(meta["val_residual_by_k"]) == {2, 4, 8}
    assert meta["k"] == 8  # the true map has rank 8


def test_identity_only_for_the_recipient(caches):
    m, _ = get_map("pusht", "dinov2", -1, "identity")
    x = torch.randn(3, 8)
    assert torch.equal(m(x), x)
    with pytest.raises(ValueError):
        _get(caches, "identity")


def test_missing_cache_says_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="cache_features.py"):
        get_map("wall", "siglip2", -1, "procrustes", cache_root=tmp_path, maps_root=tmp_path)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_val_geometry_with_a_map_trained_on_gpu():
    """Regression (jobs 1132239_1, _2): an MLP fit on cuda scored against CPU val features."""
    from pkw.align.learned import MLP
    from pkw.run.maps import val_geometry

    g = torch.Generator().manual_seed(0)
    X, Y = torch.randn(2000, 16, generator=g), torch.randn(2000, 8, generator=g)
    m = MLP(hidden=32, epochs=1, device="cuda").fit(X, Y)
    out = val_geometry(m, X[:400], Y[:400], n_frames=20)
    assert 0.0 <= out["retrieval_top1"] <= 1.0
