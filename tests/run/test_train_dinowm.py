"""scripts/train_dinowm.py: the checkpoint save names what it cannot pickle."""

from __future__ import annotations

import importlib.util
import io
import weakref

import torch

from pkw.run.common import REPO


def _script():
    spec = importlib.util.spec_from_file_location(
        "train_dinowm", REPO / "scripts" / "train_dinowm.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Opt:
    def __init__(self, target):
        self.ref = weakref.ref(target)

    def state_dict(self):
        return {"lr": 1e-3}


def test_unpicklable_optimizer_saved_as_state_dict(capsys):
    mod = _script()
    lin = torch.nn.Linear(2, 2)
    buf = io.BytesIO()
    mod._picklable_save(torch.save)({"predictor": lin, "predictor_optimizer": _Opt(lin)}, buf)
    buf.seek(0)
    back = torch.load(buf, weights_only=False)
    assert back["predictor_optimizer"] == {"state_dict": {"lr": 1e-3}}
    assert isinstance(back["predictor"], torch.nn.Linear)
    assert "predictor_optimizer.ref" in capsys.readouterr().out
