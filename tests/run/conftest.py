"""Fixtures for the S5 runner tests: a tiny real VWorldModel and fake trajectory data."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
DINO_WM = ROOT / "third_party" / "dino_wm"
sys.path.insert(0, str(ROOT / "tests" / "encoders"))
from enc_fixtures import TinyHubDinov2  # noqa: E402

NORM = transforms.Normalize([0.5] * 3, [0.5] * 3)


class TinyDinoWMEncoder(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base_model, self.name = base, "dinov2_tiny"
        self.emb_dim, self.patch_size, self.latent_ndim = base.num_features, base.patch_size, 2

    def forward(self, x):
        return self.base_model.forward_features(x)["x_norm_patchtokens"]


@pytest.fixture(scope="session")
def tiny_wm():
    """A real DINO-WM VWorldModel with tiny parts (PushT layout: 3 history frames, frameskip 5,
    proprio 4, env action 2). Returns (wm, tiny dinov2 backbone, dim)."""
    if not (DINO_WM / "models" / "visual_world_model.py").exists():
        pytest.skip("third_party/dino_wm submodule not checked out")
    sys.path.insert(0, str(DINO_WM))
    try:
        import models.vit as vit
        from models.proprio import ProprioceptiveEmbedding
        from models.visual_world_model import VWorldModel
        from models.vit import ViTPredictor
    finally:
        sys.path.remove(str(DINO_WM))
    orig_mask = vit.generate_mask_matrix

    class _CpuMask:
        def __init__(self, m):
            self.m = m

        def to(self, *_):
            return self.m

    vit.generate_mask_matrix = lambda n, w: _CpuMask(orig_mask(n, w))
    torch.manual_seed(0)
    d, pe, ae = 24, 4, 4
    base = TinyHubDinov2(dim=d)
    wm = VWorldModel(
        image_size=224,
        num_hist=3,
        num_pred=1,
        encoder=TinyDinoWMEncoder(base),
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
    wm.eval()
    return wm, base, d


class FakeTrajectories:
    """Same interface as pkw.run.data.DinoWMTrajectories, random smooth trajectories."""

    def __init__(self, lengths=(60, 45, 80, 70), hw=224, seed=0):
        g = torch.Generator().manual_seed(seed)
        self._len = list(lengths)
        self.frames = [
            torch.randint(0, 256, (T, 3, hw, hw), generator=g, dtype=torch.uint8) for T in lengths
        ]
        self.proprio = [torch.randn(T, 4, generator=g) for T in lengths]
        self.actions = [torch.randn(T, 2, generator=g) for T in lengths]

    @property
    def seq_lengths(self):
        return list(self._len)

    def get(self, i, ts):
        ts = list(ts)
        v = NORM(self.frames[i][ts].float() / 255.0)
        return {"visual": v, "proprio": self.proprio[i][ts], "act": self.actions[i][ts]}

    def all_actions(self, i):
        return self.actions[i]

    def __call__(self, episode, ts):
        return self.frames[episode][list(ts)]


@pytest.fixture
def fake_data():
    return FakeTrajectories()


def _unpatched(f):
    while getattr(f, "__pkw_chunked__", False):
        f = next(c.cell_contents for c in f.__closure__ if callable(c.cell_contents))
    return f


@pytest.fixture
def dinowm_setup():
    """pkw.wm.dinowm.setup(hub=False), undoing its global patch of the predictor attention
    afterwards, so tests that check the unpatched module still see it."""
    from pkw.wm.dinowm import setup

    try:
        setup(hub=False)
        import models.vit as vit
    except Exception as e:  # pragma: no cover
        pytest.skip(f"DINO-WM not importable: {e}")
    yield
    vit.Attention.forward = _unpatched(vit.Attention.forward)
