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
    with pytest.raises(ValueError):  # the closed loop needs MPC
        glimpse_job("pusht", "c2f", 4, "procrustes", "cem", 99, 5, mode="incremental")
    with pytest.raises(ValueError):  # the accumulated map is for the closed loop only
        glimpse_job("pusht", "c2f", 4, "ridge", "cem", 99, 5, map_fit="accumulated")
    j = glimpse_job(
        "pusht", "c2f", 2, "ridge", "mpc_cem", 99, 5, mode="incremental", map_fit="accumulated"
    )
    from pkw.run.e2_glimpse import map_donor

    assert map_donor(j) == "canvit_acc_c2f_g2" and j["mode"] == "incremental"


def test_per_t_map_jobs_keys_and_donors():
    from pkw.run.common import canvas_donor, parse_canvas_donor
    from pkw.run.e2_glimpse import glimpse_job, map_donor

    t1 = glimpse_job("pusht", "c2f", 1, "ridge", "cem", 99, 5)
    t1_per = glimpse_job("pusht", "c2f", 1, "ridge", "cem", 99, 5, map_fit="per_t")
    assert t1["key"] == t1_per["key"] and map_donor(t1_per) == "canvit"
    t4 = glimpse_job("pusht", "c2f", 4, "ridge", "cem", 99, 5)
    t4_per = glimpse_job("pusht", "c2f", 4, "ridge", "cem", 99, 5, map_fit="per_t")
    assert t4["key"] != t4_per["key"]
    assert map_donor(t4) == "canvit" and map_donor(t4_per) == "canvit_c2f_t4_pf"
    assert parse_canvas_donor(canvas_donor("eg_c2f", 8)) == ("eg_c2f", 8)
    assert parse_canvas_donor("canvit") is None and parse_canvas_donor("dinov3") is None


def test_sweep_per_t_keys_match_the_runner_and_prep_uses_canvas_donors(tmp_path):
    from pkw.run.e2_glimpse import glimpse_job
    from pkw.run.sweep import build, job_argv

    plan = build("e2_glimpse", ["pilot", "pilot_per_t"], results=tmp_path, cache_root=tmp_path)
    jobs = [j for t in plan["tasks"] for j in t["jobs"]]
    assert len(jobs) == 20 + 16  # the per-t t1 jobs are the pilot's t1 jobs
    for j in jobs:
        argv = job_argv(j)
        mf = argv[argv.index("--map-fit") + 1]
        k = glimpse_job(
            j["task"],
            j["order"],
            j["n_glimpses"],
            j["map"],
            j["planner"],
            j["seed"],
            j["n_evals"],
            j.get("glimpse_seed", 0),
            map_fit=mf,
        )["key"]
        assert k == j["key"]
    (prep,) = plan["preps"]
    assert set(prep["missing"]["fit"]) >= {"canvit", "canvit_c2f_t2_pf", "canvit_c2f_t16_pf"}
    assert "canvit_c2f_t1" not in prep["missing"]["fit"]


def test_random_order_first_glimpse_is_not_the_canvit_donor():
    from pkw.run.common import canvas_donor
    from pkw.run.e2_glimpse import glimpse_job, map_donor

    assert canvas_donor("c2f", 1) == canvas_donor("eg_c2f", 1) == "canvit"
    assert canvas_donor("random", 1) == "canvit_random_t1_pf"
    j = glimpse_job("pusht", "random", 1, "ridge", "cem", 99, 5, map_fit="per_t")
    assert j["map_fit"] == "per_t" and map_donor(j) == "canvit_random_t1_pf"
