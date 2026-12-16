"""E1 rollout runner on a tiny real VWorldModel (CPU, no checkpoint)."""

from __future__ import annotations

import json

import pytest
import torch
from einops import rearrange

from pkw.encoders.dinov2 import DINOv2Encoder
from pkw.run.e1_rollout import (
    Window,
    build_batch,
    candidate_actions,
    compare_batch,
    run,
    sample_windows,
    window_times,
)
from pkw.wm.adapter import IdentityMap, SwappedEncoder


def test_window_times_follow_dino_wm_slicing():
    hist, fut, act = window_times(Window(0, 20), num_hist=3, frameskip=5, horizon=4)
    assert hist == [10, 15, 20] and fut == [25, 30, 35, 40]
    assert act == [10, 15, 20, 25, 30, 35]  # n + H - 1 actions


def test_actions_match_trajslicer_concat(fake_data):
    """TrajSlicerDataset: frame at start + i * fs carries act[start + i fs : start + (i+1) fs]."""
    b = build_batch(fake_data, [Window(2, 20)], num_hist=3, frameskip=5, horizon=4)
    a = fake_data.actions[2]
    ref = rearrange(a[10:45], "(n f) d -> n (f d)", f=5)  # slice start 10, 7 frames
    assert torch.equal(b["acts"][0], ref[:6])
    assert b["visual_hist"].shape == (1, 3, 3, 224, 224)
    assert b["visual_future"].shape == (1, 4, 3, 224, 224)


def test_windows_are_seeded_and_fit_in_the_trajectory():
    L = [60, 45, 80, 70]
    w1 = sample_windows(L, 6, 3, 5, 4, seed=3)
    assert w1 == sample_windows(L, 6, 3, 5, 4, seed=3)
    assert w1 != sample_windows(L, 6, 3, 5, 4, seed=4)
    for w in w1:
        hist, fut, _ = window_times(w, 3, 5, 4)
        assert hist[0] >= 0 and fut[-1] <= L[w.traj] - 1
    assert len({w.traj for w in w1[:4]}) == 4  # one window per trajectory before cycling


def test_candidates_keep_truth_and_history_actions():
    acts = torch.randn(2, 6, 10)
    c = candidate_actions(acts, 3, 5, torch.linspace(0.1, 2, 4), torch.Generator().manual_seed(0))
    assert c.shape == (2, 5, 6, 10)
    assert torch.equal(c[:, 0], acts)
    assert torch.equal(c[:, :, :2], acts[:, None, :2].expand(-1, 5, -1, -1))
    assert not torch.equal(c[:, 1, 2:], acts[:, 2:])


def _identity_swap(base, d):
    return SwappedEncoder(DINOv2Encoder(model=base, device="cpu"), IdentityMap(), emb_dim=d)


def test_identity_swap_gives_native_rollouts_and_rankings(tiny_wm, fake_data):
    wm, base, d = tiny_wm
    b = build_batch(fake_data, [Window(0, 20), Window(2, 30)], 3, 5, 4)
    r = compare_batch(wm, _identity_swap(base, d), b, n_candidates=6)
    assert r["pred_native"].shape == (2, 4, 196, d)
    assert (r["pred_native"] - r["pred_swapped"]).abs().max() < 1e-4
    assert torch.allclose(r["cost_native"], r["cost_swapped"], rtol=1e-3, atol=1e-6)


def test_rollout_matches_vworldmodel_rollout(tiny_wm, fake_data):
    """Our token-level rollout equals DINO-WM's rollout on the frames themselves."""
    wm, _, _ = tiny_wm
    b = build_batch(fake_data, [Window(1, 15)], 3, 5, 3)
    with torch.no_grad():
        z, _ = wm.rollout({"visual": b["visual_hist"], "proprio": b["proprio_hist"]}, b["acts"])
    r = compare_batch(wm, _identity_swap(*tiny_wm[1:]), b, n_candidates=1)
    assert (r["pred_native"] - z["visual"][:, 3:]).abs().max() < 1e-5


class Noisy(IdentityMap):
    """Identity plus a fixed random perturbation: a bad map with a known effect."""

    name = "noisy"

    def __init__(self, d, scale):
        self.P = torch.randn(d, d, generator=torch.Generator().manual_seed(1)) * scale

    def __call__(self, X):
        return X + X @ self.P


def test_run_writes_metrics_and_bad_maps_score_worse(tiny_wm, fake_data, tmp_path):
    wm, base, d = tiny_wm
    job = {
        "num_hist": 3,
        "frameskip": 5,
        "horizon": 4,
        "n_windows": 4,
        "seed": 0,
        "n_candidates": 6,
        "key": "k",
    }
    good = run(job, wm, _identity_swap(base, d), fake_data, tmp_path / "a", batch_size=2)
    enc = DINOv2Encoder(model=base, device="cpu")
    bad = run(
        job,
        wm,
        SwappedEncoder(enc, Noisy(d, 0.5), emb_dim=d),
        fake_data,
        tmp_path / "b",
        batch_size=2,
    )
    m = json.loads((tmp_path / "a" / "metrics.json").read_text())
    assert m["n_windows"] == 4 and m["horizon"] == 4 and len(m["swapped"]["cos"]) == 4
    assert abs(good["mse_ratio_by_horizon"][0]["mse_ratio"] - 1) < 1e-3
    assert good["ranking"]["spearman"] > 0.99
    assert good["start"]["rel_residual"] < 1e-4
    assert bad["start"]["rel_residual"] > 0.1
    assert all(r["mse_ratio"] > 1 for r in bad["mse_ratio_by_horizon"])
    assert bad["ranking"]["spearman"] < good["ranking"]["spearman"]


def test_horizon_is_clipped_to_the_longest_trajectory(tiny_wm, fake_data, tmp_path):
    wm, base, d = tiny_wm
    job = {
        "num_hist": 3,
        "frameskip": 5,
        "horizon": 50,
        "n_windows": 2,
        "seed": 0,
        "n_candidates": 1,
    }
    m = run(job, wm, _identity_swap(base, d), fake_data, tmp_path, batch_size=2)
    assert m["horizon"] == (80 - 1 - 10) // 5 and m["horizon_requested"] == 50


def test_rollout_summary_table(tiny_wm, fake_data, tmp_path):
    from pkw.run.common import make_run_dir
    from pkw.run.summary import summarize_rollout

    wm, base, d = tiny_wm
    job = {
        "exp": "e1_rollout",
        "task": "pusht",
        "donor": "dinov2",
        "layer": -1,
        "map": "identity",
        "num_hist": 3,
        "frameskip": 5,
        "horizon": 3,
        "n_windows": 2,
        "seed": 0,
        "n_candidates": 4,
        "key": "k1",
    }
    out = make_run_dir(job, root=tmp_path)
    run(job, wm, _identity_swap(base, d), fake_data, out, batch_size=2)
    rows = summarize_rollout(tmp_path)
    assert [r["horizon"] for r in rows] == [1, 2, 3]
    assert rows[0]["mse_ratio"] == pytest.approx(1, abs=1e-3) and rows[0]["n_windows"] == 2


def test_mapped_targets_and_full_cost_ranking(tiny_wm, fake_data, tmp_path):
    """Known answers: identity swap -> mapped-target ratio 1 and identical full/proprio
    rankings; the mapped target is the swapped encoder's output on the true future."""
    wm, base, d = tiny_wm
    job = {
        "num_hist": 3,
        "frameskip": 5,
        "horizon": 3,
        "n_windows": 4,
        "seed": 0,
        "n_candidates": 5,
        "task": "pusht",
    }
    good = run(job, wm, _identity_swap(base, d), fake_data, tmp_path / "a", batch_size=2)
    assert abs(good["mse_ratio_mapped_by_horizon"][0]["mse_ratio"] - 1) < 1e-3
    for term in ("full", "proprio"):
        assert good[f"ranking_{term}"]["spearman"] > 0.99

    # A bad map: the mapped-target error is the prediction's error to f(E_s(future)).
    enc = DINOv2Encoder(model=base, device="cpu")
    sw = SwappedEncoder(enc, Noisy(d, 0.5), emb_dim=d)
    b = build_batch(fake_data, [Window(0, 20), Window(2, 30)], 3, 5, 3)
    r = compare_batch(wm, sw, b, n_candidates=1)
    with torch.no_grad():
        flat = rearrange(b["visual_future"], "b t ... -> (b t) ...")
        tm = rearrange(sw(flat), "(b t) p d -> b t p d", b=2)
    assert torch.allclose(r["target_mapped"], tm)
    assert not torch.allclose(r["target_mapped"], r["target"])
    # the proprio goal is the same on both sides, so proprio costs differ only via the start
    b = build_batch(fake_data, [Window(0, 20)], 3, 5, 3)
    r = compare_batch(wm, _identity_swap(base, d), b, n_candidates=4)
    assert torch.allclose(r["cost_full_native"], r["cost_native"] + r["cost_proprio_native"])
