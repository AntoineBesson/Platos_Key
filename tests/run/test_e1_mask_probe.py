"""Control (h): PushT mask readout. Known answers for the rasterizer and the readout."""

from __future__ import annotations

import pytest
import torch

from pkw.run.e1_mask_probe import TokenRidge, patch_fractions, run, soft_iou


def test_patch_fractions_known_boxes():
    from shapely.geometry import box

    step = 512 / 14
    one = box(0, step, step, 2 * step)  # exactly patch row 1, column 0
    half = box(3 * step, 0, 3.5 * step, step)  # half of patch row 0, column 3
    f = patch_fractions([(one, half)])
    assert f.shape == (1, 196, 2)
    assert f[0, 14, 0] == pytest.approx(1.0) and f[0, :, 0].sum() == pytest.approx(1.0)
    assert f[0, 3, 1] == pytest.approx(0.5) and f[0, :, 1].sum() == pytest.approx(0.5)


def test_pusht_geometry_matches_the_rendered_frame():
    pytest.importorskip("pymunk")
    from pkw.run.e1_mask_probe import pusht_geometries
    from pkw.wm.dinowm import setup

    try:
        setup(hub=False)
        from env.pusht.pusht_env import PushTEnv
    except Exception as e:  # pragma: no cover
        pytest.skip(f"PushT env not importable: {e}")
    state = torch.tensor([[120.0, 380.0, 300.0, 200.0, 0.7]])
    agent, block = pusht_geometries(state)[0]
    assert agent.centroid.x == pytest.approx(120, abs=0.5) and agent.area == pytest.approx(
        3.14159 * 15**2, rel=0.02
    )
    env = PushTEnv(render_size=224)
    env.reset()
    env._set_state(state[0].numpy())
    img = torch.from_numpy(env._render_frame("rgb_array").copy()).float()  # [224, 224, 3]
    f = patch_fractions([(agent, block)])[0].reshape(14, 14, 2)
    px = img.reshape(14, 16, 14, 16, 3).mean((1, 3))  # mean colour per patch
    blue = px[..., 2] - px[..., 0]
    assert blue[f[..., 0] > 0.4].min() > 20  # agent patches are blue
    gray = 255 - px.mean(-1)
    assert gray[f[..., 1] > 0.5].min() > 40  # block patches are dark
    assert gray[(f.sum(-1) == 0)].median() < 20  # most empty patches are near white
    assert block.area == pytest.approx(float(f[..., 1].sum()) * (512 / 14) ** 2, rel=0.01)


def test_readout_retention_identity_and_floor():
    g = torch.Generator().manual_seed(0)
    n, P, D = 120, 196, 16
    y = torch.rand(3 * n, P, 2, generator=g) ** 4
    A = torch.randn(2, D, generator=g)
    frames = (y @ A + 0.05 * torch.randn(3 * n, P, D, generator=g)).reshape(3 * n, -1)
    sp = {
        "fit": (frames[:n], y[:n]),
        "val": (frames[n : 2 * n], y[n : 2 * n]),
        "test": (frames[2 * n :], y[2 * n :]),
    }
    Q = torch.linalg.qr(torch.randn(D, D, generator=g))[0]

    def native(x):
        return x.reshape(len(x), P, D)

    m = run(
        native,
        {"same": native, "rotated": lambda x: native(x) @ Q},
        {"own_rot": lambda x: native(x) @ Q},
        sp,
    )
    rows = {r["config"]: r for r in m["rows"]}
    assert rows["native"]["miou"] > 0.8
    assert rows["same"]["retention"] == pytest.approx(1.0)
    assert rows["rotated"]["retention"] < 0.8  # the DINOv2 readout looks in the wrong place
    assert rows["own_rot/own_probe"]["miou"] == pytest.approx(rows["native"]["miou"], abs=0.02)


def test_soft_iou_and_ridge_shapes():
    t = torch.rand(4, 10, 2)
    assert torch.allclose(soft_iou(t, t), torch.ones(4, 2))
    r = TokenRidge(1e-6).fit(torch.randn(4, 10, 3), t)
    assert r.predict(torch.randn(5, 10, 3)).shape == (5, 10, 2)
