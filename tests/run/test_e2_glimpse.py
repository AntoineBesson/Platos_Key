"""E2 runner wiring with a stand-in glimpse encoder (S4's API) and a fake planner."""

from __future__ import annotations

import json

import pytest
import torch

from pkw.run.common import make_run_dir
from pkw.run.e2_glimpse import glimpse_job, run
from pkw.types import TokenGrid
from pkw.wm.adapter import IdentityMap


class StubGlimpse:
    """Follows build_canvas_encoder's return type: Encoder + pixels_seen / coverage."""

    model_id, dim, grid = "canvit_vitb16", 384, (14, 14)

    def __init__(self, t):
        self.t, self.pixels_seen, self.coverage = t, None, None

    def encode(self, frames, layers):
        b = frames.shape[0]
        self.pixels_seen = torch.full((b,), min(1.0, self.t / 16))
        self.coverage = torch.full((b,), min(1.0, self.t / 8))
        return {-1: TokenGrid(torch.zeros(b, 14, 14, 384), None, self.model_id, -1)}


def test_e2_plans_through_the_swapped_canvas_and_logs_pixels(tmp_path):
    seen = {}

    def fake_run_plan(config_name, overrides, out_dir, encoder=None):
        x = torch.zeros(3, 3, 224, 224)  # what DINO-WM hands the encoder: normalized frames
        seen["z"] = encoder(x)
        return {"logs": {"final_eval/success_rate": 0.4}, "seconds": 10.0, "cfg": {"n_evals": 5}}

    job = glimpse_job("pusht", "c2f", 4, "procrustes", "cem", 99, 5)
    out = make_run_dir(job, root=tmp_path)
    m = run(job, tmp_path, out, StubGlimpse(4), IdentityMap(), run_plan=fake_run_plan)
    assert seen["z"].shape == (3, 196, 384)
    saved = json.loads((out / "metrics.json").read_text())
    assert saved["n_glimpses"] == 4 and saved["order"] == "c2f"
    assert saved["pixels_seen"] == pytest.approx(0.25) and saved["coverage"] == pytest.approx(0.5)
    assert m["n_successes"] == 2 and saved["n_encode_calls"] == 1


def test_e2_rejects_unwired_modes_and_unknown_orders():
    with pytest.raises(ValueError):
        glimpse_job("pusht", "spiral", 4, "procrustes", "cem", 99, 5)
    with pytest.raises(NotImplementedError):
        glimpse_job("pusht", "c2f", 4, "procrustes", "mpc_cem", 99, 5, mode="incremental")
