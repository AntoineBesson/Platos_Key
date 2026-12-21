"""Control (d): a map trained through the frozen world model, on a tiny real VWorldModel."""

from __future__ import annotations

import torch

from pkw.run.wm_map import MAP_NAME, WMLinear, predict_visual, train_wm_map


def _windows(wm, A, n, seed, d):
    """Native history tokens Y and donor tokens X = Y A (A invertible): the right map is A^-1."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randn(n, 3, 196, d, generator=g)
    return {
        "x": y @ A,
        "y": y,
        "proprio": torch.randn(n, 3, 4, generator=g),
        "acts": torch.randn(n, 4, 10, generator=g),  # num_hist + horizon - 1 = 4 (horizon 2)
    }


def test_training_through_the_predictor_lowers_function_loss(tiny_wm):
    wm, _, d = tiny_wm
    g = torch.Generator().manual_seed(0)
    A = torch.eye(d) + 0.3 * torch.randn(d, d, generator=g)
    tr, va = _windows(wm, A, 24, 1, d), _windows(wm, A, 8, 2, d)
    Ainv = torch.linalg.inv(A)
    init = WMLinear(Ainv + 0.2 * torch.randn(d, d, generator=g), torch.zeros(d))
    m, info = train_wm_map(wm, init, tr, va, epochs=8, lrs=(3e-3,), batch=8)
    assert info["val_loss_best"] < 0.7 * info["val_loss_init"]
    # the trained map moves towards the true inverse
    assert (m.W - Ainv).norm() < (init.W - Ainv).norm()
    # and the predictions it gives match the native ones better than the init's
    with torch.no_grad():
        nat = predict_visual(wm, va["y"], va["proprio"], va["acts"])
        e0 = ((predict_visual(wm, va["x"] @ init.W, va["proprio"], va["acts"]) - nat) ** 2).mean()
        e1 = ((predict_visual(wm, m(va["x"]), va["proprio"], va["acts"]) - nat) ** 2).mean()
    assert e1 < e0
    assert all(not p.requires_grad for p in wm.parameters())


def test_wm_linear_round_trips_and_needs_ridge_first(tmp_path):
    from pkw.align.ridge import Ridge
    from pkw.run.controls import load_any_map, with_references

    X, Y = torch.randn(200, 6), torch.randn(200, 4)
    r = Ridge(alpha=1e-3).fit(X, Y)
    w = WMLinear.from_affine(r)
    assert torch.allclose(w(X), r(X), atol=1e-5)
    w2 = load_any_map(w.state_dict())
    assert torch.allclose(w2(X), w(X)) and w2.name == MAP_NAME
    assert with_references([("dinov3", -1, "wm_linear")]) == [
        ("dinov3", -1, "ridge"),
        ("dinov3", -1, "wm_linear"),
    ]
