"""Control (c): the donor encoder DINO-WM trains with, and the planning hook-up."""

from __future__ import annotations

import pickle

import pytest
import torch

from pkw.run.donor_wm import DonorEncoder, own_wm_model
from pkw.run.e1_plan import plan_job, plan_overrides
from pkw.types import TokenGrid


class _Fake:
    def __init__(self):
        self.device = "cpu"
        self.seen = None

    def encode(self, frames, layers):
        self.seen = frames
        b = frames.shape[0]
        return {-1: TokenGrid(torch.ones(b, 14, 14, 8) * frames.float().mean(), None, "f", -1)}


def test_donor_encoder_interface_and_pickling(monkeypatch):
    enc = DonorEncoder("dinov3", dim=8, patch=16)
    fake = _Fake()
    monkeypatch.setattr(enc, "_encoder", lambda device: fake)
    x = torch.zeros(2, 3, 224, 224)  # normalized frames: 0 -> grey 128
    z = enc(x)
    assert z.shape == (2, 196, 8) and fake.seen.dtype == torch.uint8
    assert int(fake.seen.float().mean()) == 128
    assert "dino" not in enc.name  # DINO-WM must not resize the frames
    assert len(list(enc.parameters())) == 1  # the encoder optimizer needs one; it is frozen
    assert not any(p.requires_grad for p in enc.parameters())
    enc._enc = object()
    back = pickle.loads(pickle.dumps(DonorEncoder("siglip2")))
    assert back._enc is None and back.donor == "siglip2"


def test_own_wm_plans_with_its_own_checkpoint(tmp_path):
    job = plan_job("pusht", "dinov3", -1, "own_wm", "cem", 99, 5)
    _, ov = plan_overrides(job, tmp_path)
    assert f"model_name={own_wm_model('pusht', 'dinov3')}" in ov
    assert own_wm_model("pusht", "dinov3") == "pusht_dinov3_wm"


def test_train_overrides_compose_with_dino_wm_train_config(tmp_path, dinowm_setup):
    """The overrides are valid for DINO-WM's own conf/train.yaml and instantiate our encoder."""
    pytest.importorskip("hydra", reason="hydra comes with the wm extra")
    import hydra
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from pkw.run.donor_wm import train_overrides
    from pkw.wm.dinowm import DINO_WM_DIR

    with initialize_config_dir(config_dir=str(DINO_WM_DIR / "conf"), version_base=None):
        native = compose(config_name="train", overrides=["env=pusht"])
    (tmp_path / "outputs" / "pusht").mkdir(parents=True)
    OmegaConf.save(native, tmp_path / "outputs" / "pusht" / "hydra.yaml")
    ov, out = train_overrides("pusht", "dinov3", tmp_path, epochs=3, batch_size=None)
    assert out.name == "pusht_dinov3_wm"
    with initialize_config_dir(config_dir=str(DINO_WM_DIR / "conf"), version_base=None):
        cfg = compose(config_name="train", overrides=[o for o in ov if not o.startswith("hydra.")])
    assert cfg.training.epochs == 3 and cfg.has_decoder is False
    assert cfg.frameskip == native.frameskip and cfg.num_hist == native.num_hist
    enc = hydra.utils.instantiate(cfg.encoder)
    assert isinstance(enc, DonorEncoder) and enc.emb_dim == 768 and enc.donor == "dinov3"


def test_donor_module_stays_out_of_checkpoint(monkeypatch, tmp_path):
    import io
    import weakref

    from pkw.run import controls

    class ModDonor(torch.nn.Module, _Fake):
        def __init__(self):
            torch.nn.Module.__init__(self)
            _Fake.__init__(self)
            self.lin = torch.nn.Linear(2, 2)
            self.ref = weakref.ref(self.lin)  # unpicklable, as in the HF donor (job 1159360)

    monkeypatch.setattr(controls, "build_donor", lambda name, device=None, **k: ModDonor())
    enc = DonorEncoder("dinov3", dim=8, patch=16)
    enc(torch.zeros(1, 3, 224, 224))
    assert isinstance(enc._enc, ModDonor)
    assert list(enc.state_dict()) == ["_dummy"] and len(list(enc.parameters())) == 1
    torch.save({"encoder": enc}, io.BytesIO())


def test_num_workers_override(tmp_path):
    OmegaConf = pytest.importorskip("omegaconf").OmegaConf

    from pkw.run.common import TASKS
    from pkw.run.donor_wm import train_overrides

    d = tmp_path / "outputs" / TASKS["pusht"][0]
    d.mkdir(parents=True)
    OmegaConf.save({"env": {"name": "pusht"}}, d / "hydra.yaml")
    ov, _ = train_overrides("pusht", "dinov3", tmp_path, 1, None, num_workers=7)
    assert "env.num_workers=7" in ov
