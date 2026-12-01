"""E1 planning runner: overrides match E0, metrics, and the test-once guard (fake planner)."""

from __future__ import annotations

import json

import pytest

from pkw.run.common import guard_test_once, make_run_dir
from pkw.run.e1_plan import plan_job, plan_overrides, run


def test_overrides_match_e0_open_loop_and_mpc(tmp_path):
    j = plan_job("wall", "dinov3", -1, "procrustes", "cem", 101, 5)
    name, ov = plan_overrides(j, tmp_path)
    assert name == "plan"
    assert ov[:2] == ["planner=cem", "goal_source=random_state"]
    assert "model_name=wall_single" in ov and "seed=101" in ov and "n_evals=5" in ov
    name, ov = plan_overrides(plan_job("pusht", "dinov3", -1, "ridge", "mpc_cem", 99, 5), tmp_path)
    assert name == "plan_pusht" and "planner.max_iter=5" in ov


def test_job_key_ignores_nothing_that_matters():
    a = plan_job("pusht", "dinov3", -1, "procrustes", "cem", 99, 5)
    assert a["key"] != plan_job("pusht", "dinov3", -1, "procrustes", "cem", 100, 5)["key"]
    assert a["key"] != plan_job("pusht", "siglip2", -1, "procrustes", "cem", 99, 5)["key"]
    assert a["key"] == plan_job("pusht", "dinov3", -1, "procrustes", "cem", 99, 5)["key"]


def test_run_writes_metrics_and_test_runs_once(tmp_path):
    calls = []

    def fake_run_plan(config_name, overrides, out_dir, encoder=None):
        calls.append((config_name, overrides, encoder))
        return {"logs": {"final_eval/success_rate": 0.6}, "seconds": 50.0, "cfg": {"n_evals": 5}}

    job = plan_job("pusht", "dinov3", -1, "procrustes", "cem", 99, 5)
    out = make_run_dir(job, root=tmp_path)
    m = run(
        job,
        tmp_path,
        out,
        encoder="ENC",
        run_plan=fake_run_plan,
        map_meta={"geometry": {"cka": 0.5}},
    )
    assert calls[0][2] == "ENC"
    saved = json.loads((out / "metrics.json").read_text())
    assert saved["n_successes"] == 3 and saved["seconds_per_episode"] == 10.0
    assert m["map_geometry"] == {"cka": 0.5}
    with pytest.raises(RuntimeError, match="rule 4"):
        guard_test_once(job, root=tmp_path)
    guard_test_once(job, root=tmp_path, force=True)
