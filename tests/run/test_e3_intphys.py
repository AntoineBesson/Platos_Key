"""E3 runner on a tiny random V-JEPA 2 and a fake IntPhys dev folder (CPU)."""

from __future__ import annotations

import json

import pytest
import torch

from pkw.run.e3_intphys import (
    IntPhysDev,
    VJEPARecipient,
    accuracy_ci,
    calibrate,
    diagnose,
    pairwise_accuracy,
    retention,
    run,
    split_sets,
    static_clip,
    tubelet_tokens,
    window_starts,
)
from pkw.types import TokenGrid


def _tiny_vjepa():
    from transformers import VJEPA2Config, VJEPA2Model

    torch.manual_seed(0)
    cfg = VJEPA2Config(
        crop_size=32,
        patch_size=16,
        frames_per_clip=16,
        hidden_size=32,
        num_attention_heads=2,
        num_hidden_layers=1,
        pred_hidden_size=32,
        pred_num_attention_heads=2,
        pred_num_hidden_layers=1,
        num_pooler_layers=1,
    )
    return VJEPARecipient(VJEPA2Model(cfg), size=32)


def _fake_intphys(root, n_sets=4, n_frames=24):
    from torchvision.io import write_png

    g = torch.Generator().manual_seed(0)
    for b in ("O1", "O2"):
        for s in range(n_sets):
            base = torch.randint(0, 256, (3, 40, 40), generator=g, dtype=torch.uint8)
            for mv in range(1, 5):
                d = root / b / f"{s:04d}" / str(mv)
                (d / "scene").mkdir(parents=True)
                possible = mv <= 2
                (d / "status.json").write_text(json.dumps({"header": {"is_possible": possible}}))
                for t in range(n_frames):
                    f = torch.roll(base, shifts=t, dims=2)
                    if not possible and t >= n_frames // 2:
                        f = 255 - f  # an abrupt, impossible change
                    write_png(f, str(d / "scene" / f"scene_{t:03d}.png"))


def test_intphys_layout_labels_and_split(tmp_path):
    _fake_intphys(tmp_path)
    data = IntPhysDev(tmp_path, blocks=("O1", "O2"))
    sets = data.sets()
    assert len(sets) == 8 and all(len(v) == 4 for v in sets.values())
    assert sum(m.possible for m in data.movies) == 16
    val, test = split_sets(list(sets), seed=0)
    assert not set(val) & set(test) and len(val) == len(test) == 4
    assert {s[:2] for s in val} == {"O1", "O2"}  # split per block
    assert split_sets(list(sets), seed=0) == (val, test)
    assert IntPhysDev.frames(data.movies[0], step=3).shape == (8, 3, 40, 40)


def test_pairwise_accuracy_and_retention_known_answers():
    s = {"a": [(True, 1.0), (True, 2.0), (False, 3.0), (False, 0.5)]}
    assert float(pairwise_accuracy(s)[0]) == pytest.approx(0.5)  # 2 of 4 pairs
    s2 = {"b": [(True, 1.0), (False, 2.0)]}
    assert float(pairwise_accuracy(s2)[0]) == 1.0
    ci = accuracy_ci(torch.tensor([1.0, 1.0, 0.5, 1.0]))
    assert ci["acc"] == pytest.approx(0.875) and ci["lo"] <= ci["acc"] <= ci["hi"]
    nat = {"acc": 0.9, "lo": 0.8, "hi": 0.95}
    assert retention({"acc": 0.7}, nat) == pytest.approx(0.5)
    assert retention({"acc": 0.7}, {"acc": 0.55, "lo": 0.45, "hi": 0.6}) is None


def test_clip_helpers():
    clip = torch.arange(6).reshape(1, 6, 1, 1, 1).expand(1, 6, 3, 2, 2)
    assert static_clip(clip)[0, :, 0, 0, 0].tolist() == [0, 0, 2, 2, 4, 4]
    tok = torch.arange(5.0).reshape(5, 1, 1, 1)
    assert tubelet_tokens(tok, "first").flatten().tolist() == [0.0, 2.0]
    assert tubelet_tokens(tok, "mean").flatten().tolist() == [0.5, 2.5]
    assert window_starts(10, 4, 3) == [0, 3, 6] and window_starts(3, 4, 1) == []


def test_recipient_shapes():
    rec = _tiny_vjepa()
    clip = torch.randint(0, 256, (2, 8, 3, 40, 40), dtype=torch.uint8)
    z = rec.encode(clip)
    assert z.shape == (2, 4, 2, 2, 32)
    p = rec.predict(z[:, :2], 2)
    assert p.shape == (2, 2, 2, 2, 32)


class FrameEnc:
    """An image donor stand-in: a fixed random projection of 16 px patch means."""

    def __init__(self, d=12):
        self.W = torch.randn(3, d, generator=torch.Generator().manual_seed(3))

    def encode(self, frames, layers):
        x = torch.nn.functional.adaptive_avg_pool2d(frames.float() / 255, 2)  # [B, 3, 2, 2]
        tok = x.permute(0, 2, 3, 1) @ self.W
        return {-1: TokenGrid(tok, None, "fake", -1)}


def test_run_end_to_end(tmp_path):
    _fake_intphys(tmp_path / "dev")
    rec = _tiny_vjepa()
    res = run(
        rec,
        {"fake": FrameEnc()},
        ["ridge", "random_orthogonal"],
        IntPhysDev(tmp_path / "dev", blocks=("O1", "O2")),
        tmp_path / "out",
        frame_step=2,
        window=8,
        stride=2,
        contexts=(4,),
        aggs=("max", "mean"),
    )
    cfgs = {(r["block"], r["config"]) for r in res["rows"]}
    for b in ("O1", "O2"):
        for c in ("native", "static", "fake/ridge", "fake/random_orthogonal"):
            assert (b, c) in cfgs
    assert res["choices"]["context_frames"] == 4
    assert set(res["choices"]["pairing_val_residual"]) == {"fake/first", "fake/mean"}
    assert (tmp_path / "out" / "metrics.json").exists()


def test_diagnose_reports_flags_and_reversed_targets(tmp_path):
    _fake_intphys(tmp_path / "dev", n_sets=1)
    d = diagnose(_tiny_vjepa(), IntPhysDev(tmp_path / "dev", blocks=("O1", "O2")), 1, 2, 8, 2, (4,))
    rows = d["movies"]
    assert len(rows) == 8  # 1 set x 4 movies x 2 blocks
    assert [r["possible"] for r in rows[:4]] == [True, True, False, False]
    assert rows[0]["header"] == {"is_possible": True}
    assert rows[0]["first_files"][0] == "scene_000.png"
    n = len(rows[0]["c4_surprise"])
    assert n > 0
    assert len(rows[0]["c4_surprise_target_reversed"]) == len(rows[0]["c4_copy_last"]) == n


def test_surprise_targets_are_layer_normed():
    from pkw.run.e3_intphys import target_norm

    x = torch.randn(2, 3, 4, 4, 8) * 5 + 2
    y = target_norm(x)
    assert torch.allclose(y.mean(-1), torch.zeros(2, 3, 4, 4), atol=1e-5)
    assert torch.allclose(y.var(-1, unbiased=False), torch.ones(2, 3, 4, 4), atol=1e-3)


def test_calibrate_grid_rows(tmp_path):
    _fake_intphys(tmp_path / "dev", n_sets=4)
    grid = {"frame_step": (1, 2), "window": (8,), "context": (4, 8)}
    d = calibrate(_tiny_vjepa(), IntPhysDev(tmp_path / "dev", blocks=("O1", "O2")), 2, 2, grid=grid)
    keys = {(r["frame_step"], r["window"], r["context"], r["agg"], r["block"]) for r in d["rows"]}
    # context 8 is not below the window, so only context 4; blocks O1, O2 and all
    assert len(keys) == 2 * 1 * 1 * 2 * 3
    assert all(r["n_sets"] == (4 if r["block"] == "all" else 2) for r in d["rows"])
