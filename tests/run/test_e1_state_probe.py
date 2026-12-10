"""Known-answer tests for the PushT pose probe (pkw.run.e1_state_probe)."""

from __future__ import annotations

import math

import pytest
import torch

from pkw.run.e1_state_probe import (
    RidgeProbe,
    pose_errors,
    pose_targets,
    ratio_ci,
    run,
    sample_frames,
    split_episodes,
)


def _states(n, g):
    xy = torch.rand(n, 4, generator=g) * 400 + 50
    ang = torch.rand(n, 1, generator=g) * 2 * math.pi
    return torch.cat([xy, ang, torch.zeros(n, 2)], 1)  # extra velocity dims are ignored


def test_pose_targets_and_errors_known_answer():
    s = torch.tensor([[10.0, 20.0, 30.0, 40.0, 0.1]])
    y = pose_targets(s)
    assert torch.allclose(y, torch.tensor([[10, 20, 30, 40, math.cos(0.1), math.sin(0.1)]]))
    # 3-4-5 offset on the agent, block angle off by 30 degrees across the 0 / 2 pi seam
    pred = pose_targets(torch.tensor([[13.0, 24.0, 30.0, 40.0, 0.1 - math.radians(30)]]))
    e = pose_errors(pred, y)
    assert float(e["pos"]) == pytest.approx(5.0)
    assert float(e["angle_deg"]) == pytest.approx(30.0, abs=1e-3)
    assert float(e["ok"]) == 0.0  # 30 deg is outside the 20 deg tolerance
    e2 = pose_errors(
        pose_targets(torch.tensor([[13.0, 24.0, 30.0, 40.0, 6.2]])),
        pose_targets(torch.tensor([[10.0, 20.0, 30.0, 40.0, 0.0]])),
    )
    assert float(e2["angle_deg"]) == pytest.approx(math.degrees(2 * math.pi - 6.2), abs=1e-3)
    assert float(e2["ok"]) == 1.0


def test_ridge_probe_recovers_linear_targets():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(200, 50, generator=g)
    W = torch.randn(50, 3, generator=g)
    p = RidgeProbe(1e-8).fit(X, X @ W + 5)
    Xt = torch.randn(30, 50, generator=g)
    assert torch.allclose(p.predict(Xt), Xt @ W + 5, atol=1e-3)
    # heavy ridge shrinks toward the training mean
    p_big = RidgeProbe(1e6).fit(X, X @ W + 5)
    assert torch.allclose(p_big.predict(Xt), (X @ W + 5).mean(0).expand(30, 3), atol=0.05)


def test_ratio_ci_and_splits():
    num, den = torch.tensor([1.0, 0.0] * 50), torch.ones(100)
    r, lo, hi = ratio_ci(num, den)
    assert r == pytest.approx(0.5) and lo < 0.5 < hi
    fit, val = split_episodes(20, 0.15, 0)
    assert not set(fit) & set(val) and len(val) == 3 and len(fit) == 17
    pairs = sample_frames([3, 4, 5], [0, 2], 100, 0)
    assert all(e in (0, 2) and t < [3, 4, 5][e] for e, t in pairs) and len(pairs) == 8


def test_run_identity_keeps_pose_rotation_needs_own_probe():
    """Frames *are* features here: tokens = pose @ A (+ noise), 4 tokens of 8 dims."""
    g = torch.Generator().manual_seed(0)
    A = torch.randn(6, 32, generator=g)
    Q, _ = torch.linalg.qr(torch.randn(32, 32, generator=g))

    def make(n):
        s = _states(n, g)
        x = pose_targets(s) @ A + 0.01 * torch.randn(n, 32, generator=g)
        return x.reshape(n, 4, 8), s

    splits = {"fit": make(400), "val": make(100), "test": make(300)}
    native = lambda x: x  # noqa: E731
    rotated = lambda x: (x.reshape(len(x), 32) @ Q).reshape(len(x), 4, 8)  # noqa: E731
    res = run(
        native, {"same": native, "rotated": rotated}, {"rotated": rotated}, splits, mapped_own=True
    )
    rows = {r["config"]: r for r in res["rows"]}
    assert rows["native"]["in_tolerance"] > 0.95
    assert rows["same"]["retention"] == pytest.approx(1.0)
    assert rows["rotated"]["retention"] < 0.2  # the DINOv2 probe can't read a rotated space
    assert rows["rotated/own_probe"]["retention"] > 0.95  # but the pose is all still there
    assert (
        rows["rotated/retrained_probe"]["retention"] > 0.95
    )  # and a readout on the output finds it
    assert res["n_test"] == 300


def test_native_path_through_a_real_world_model(tiny_wm):
    """main() featurizes with encode_visual on single frames; check shapes on a real VWorldModel."""
    from pkw.run.e1_rollout import encode_visual
    from pkw.run.e1_state_probe import featurize

    wm, _base, d = tiny_wm
    frames = torch.rand(5, 3, 224, 224) * 2 - 1
    feats = featurize(lambda x: encode_visual(wm, x[:, None])[:, 0], frames, batch=2)
    assert feats.shape == (5, 196 * d)
