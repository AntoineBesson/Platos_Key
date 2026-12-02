import importlib.util
import json
from pathlib import Path

import pytest
import torch
from enc_fixtures import TinyHubDinov2, frames, tiny_dinov3
from safetensors import safe_open
from safetensors.torch import load_file

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "cache_features.py"


@pytest.fixture(scope="module")
def cf():
    spec = importlib.util.spec_from_file_location("cache_features", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_split_is_disjoint_deterministic_and_capped(cf):
    lengths = [50] * 40
    a = cf.make_split(lengths, seed=0, stride=5, max_frames=100, max_val_frames=20)
    b = cf.make_split(lengths, seed=0, stride=5, max_frames=100, max_val_frames=20)
    c = cf.make_split(lengths, seed=1, stride=5, max_frames=100, max_val_frames=20)
    assert a == b and a != c
    assert not set(a["fit_episodes"]) & set(a["val_episodes"])
    assert len(a["val_episodes"]) == 4
    assert len(a["fit"]) == 100 and len(a["val"]) == 20
    assert {e for e, _ in a["fit"]} <= set(a["fit_episodes"])
    assert all(t % 5 == 0 for _, t in a["fit"])


def test_split_file_is_reused_and_guarded(cf, tmp_path):
    p = tmp_path / "s.json"
    s1 = cf.load_or_make_split(p, [20] * 10, seed=0)
    assert cf.load_or_make_split(p, [20] * 10, seed=0) == s1
    with pytest.raises(ValueError):
        cf.load_or_make_split(p, [20] * 10, seed=3)


def test_resolve_layers(cf):
    assert cf.resolve_layers(["final"], 12) == [-1]
    assert cf.resolve_layers(["mid"], 12) == [-1, 6, 8, 10]
    assert cf.resolve_layers(["mid"], 0) == [-1]
    assert cf.resolve_layers(["-1", "3"], 12) == [-1, 3]


def _source(n_eps=3, T=12, seed_off=0):
    vids = {e: frames(b=T, h=64, w=64, seed=e + seed_off) for e in range(n_eps)}
    return lambda e, ts: vids[e][list(ts)]


@pytest.mark.parametrize("which", ["dinov2", "dinov3"])
def test_cache_split_roundtrip(cf, tmp_path, which):
    if which == "dinov2":
        from pkw.encoders.dinov2 import DINOv2Encoder

        torch.manual_seed(0)
        enc = DINOv2Encoder(model=TinyHubDinov2(), grid=(14, 14), device="cpu")
    else:
        from pkw.encoders.dinov3 import DINOv3Encoder

        enc = DINOv3Encoder(model=tiny_dinov3(), grid=(14, 14), device="cpu")
    src = _source()
    ids = [(2, 0), (0, 5), (0, 1), (1, 11), (2, 3)]
    paths = cf.cache_split(
        enc,
        src,
        ids,
        [-1, 1],
        tmp_path,
        "pusht",
        "fit",
        batch_size=2,
        metadata={"seed": 0, "git_sha": "abc"},
    )
    assert set(paths) == {-1, 1}
    p = paths[-1]
    assert p == tmp_path / enc.model_id / "layer-1" / "pusht" / "fit.safetensors"
    t = load_file(str(p))
    assert t["tokens"].dtype == torch.float16 and t["tokens"].shape == (5, 14, 14, enc.dim)
    assert t["cls"].shape == (5, enc.dim)
    assert t["frame_ids"].tolist() == [list(i) for i in ids]
    for row, (e, ts) in enumerate(ids):
        ref = enc.encode(src(e, [ts]), [-1])[-1].tokens[0]
        assert torch.allclose(t["tokens"][row].float(), ref, atol=2e-2, rtol=1e-2)
    with safe_open(str(p), "pt") as f:
        meta = f.metadata()
    assert meta["layer"] == "-1" and meta["git_sha"] == "abc" and meta["split"] == "fit"
    assert not (tmp_path / ".tmp").exists()


def test_main_end_to_end_on_fake_dataset(cf, tmp_path, monkeypatch):
    """Runs main() with a fake DINO-WM dataset and a tiny encoder; checks run outputs (rule 5)."""
    import pickle

    root = tmp_path / "data" / "train"
    root.mkdir(parents=True)
    (root / "seq_lengths.pkl").write_bytes(pickle.dumps([12, 12, 12, 12]))
    vids = {e: frames(b=12, h=64, w=64, seed=e) for e in range(4)}

    class FakeFrames:
        def __init__(self, r):
            self.seq_lengths = [12] * 4

        def __call__(self, e, ts):
            return vids[e][list(ts)]

    def fake_build(name, **kw):
        from pkw.encoders.dinov2 import DINOv2Encoder

        torch.manual_seed(0)
        return DINOv2Encoder(model=TinyHubDinov2(), grid=(14, 14), device="cpu")

    import pkw.encoders

    monkeypatch.setattr(cf, "DinoWMVideoFrames", FakeFrames)
    monkeypatch.setattr(pkw.encoders, "build_encoder", fake_build)
    rc = cf.main(
        [
            "--data-dir",
            str(tmp_path / "data"),
            "--out",
            str(tmp_path / "cache"),
            "--results",
            str(tmp_path / "results"),
            "--stride",
            "4",
            "--layers",
            "mid",
        ]
    )
    assert rc == 0
    runs = list((tmp_path / "results" / "cache").iterdir())
    assert len(runs) == 1
    m = json.loads((runs[0] / "metrics.json").read_text())
    assert (runs[0] / "config.yaml").exists() and m["seed"] == 0
    info = m["encoders"]["dinov2_vits14"]
    assert info["layers"] == [-1, 1] and not info["grid_resized"]
    assert (tmp_path / "cache" / "splits" / "pusht_seed0.json").exists()


def test_video_frame_source_reads_dino_wm_layout(cf, tmp_path):
    av = pytest.importorskip("av")
    import pickle

    import numpy as np

    (tmp_path / "obses").mkdir()
    (tmp_path / "seq_lengths.pkl").write_bytes(pickle.dumps([6]))
    with av.open(str(tmp_path / "obses" / "episode_000.mp4"), "w") as c:
        s = c.add_stream("mpeg4", rate=10)
        s.width = s.height = 64
        s.pix_fmt = "yuv420p"
        for t in range(6):
            img = np.full((64, 64, 3), 40 * t, dtype=np.uint8)
            for pkt in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(pkt)
        for pkt in s.encode():
            c.mux(pkt)
    src = cf.DinoWMVideoFrames(tmp_path)
    assert src.seq_lengths == [6]
    x = src(0, [1, 4])
    assert x.dtype == torch.uint8 and x.shape == (2, 3, 64, 64)
    assert abs(x[0].float().mean().item() - 40) < 6 and abs(x[1].float().mean().item() - 160) < 6
    with pytest.raises(IndexError):
        src(0, [9])


def test_concurrent_envs_do_not_share_temp_files(cf, tmp_path):
    """Regression (1 Dec 2026, Wall prep SIGBUS): two envs cached at the same time, same encoder
    and split, used one memmap file. Here a second env is cached in full while the first is
    between batches; both caches must hold their own frames."""
    from pkw.encoders.dinov2 import DINOv2Encoder

    torch.manual_seed(0)
    enc = DINOv2Encoder(model=TinyHubDinov2(), grid=(14, 14), device="cpu")
    src_a, src_b = _source(seed_off=0), _source(seed_off=100)
    ids = [(0, 0), (1, 2), (2, 4)]
    state = {"done": False}

    def interleaved(e, ts):
        if not state["done"]:  # first episode of env A read, its memmap is open: run env B now
            state["done"] = True
            cf.cache_split(enc, src_b, ids, [-1], tmp_path, "wall", "fit", batch_size=1)
        return src_a(e, ts)

    p = cf.cache_split(enc, interleaved, ids, [-1], tmp_path, "point_maze", "fit", batch_size=1)[-1]
    for env, src in (("point_maze", src_a), ("wall", src_b)):
        t = load_file(str(tmp_path / enc.model_id / "layer-1" / env / "fit.safetensors"))
        for row, (e, ts) in enumerate(ids):
            ref = enc.encode(src(e, [ts]), [-1])[-1].tokens[0]
            assert torch.allclose(t["tokens"][row].float(), ref, atol=2e-2, rtol=1e-2), env
    assert p.exists() and not (tmp_path / ".tmp").exists()
