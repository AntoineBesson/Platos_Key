"""Sweep launcher (expansion, keys, estimate, array files) and summary tables."""

from __future__ import annotations

import json

import pytest
import yaml

from pkw.run import sweep
from pkw.run.common import expand_jobs, job_key, load_exp_config
from pkw.run.e1_plan import plan_job
from pkw.run.e2_glimpse import glimpse_job
from pkw.run.summary import (
    geometry_vs_function,
    retention_ci,
    summarize_plan,
)


def test_config_jobs_have_the_runners_keys():
    """The launcher must recognise finished runs: its keys equal the runners' own keys."""
    j = expand_jobs(load_exp_config("e1_plan"), ["week3"])[0]
    assert (
        j["key"]
        == plan_job(
            j["task"], j["donor"], j["layer"], j["map"], j["planner"], j["seed"], j["n_evals"]
        )["key"]
    )
    g = expand_jobs(load_exp_config("e2_glimpse"), ["pilot"])[0]
    assert (
        g["key"]
        == glimpse_job(
            g["task"], g["order"], g["n_glimpses"], g["map"], g["planner"], g["seed"], g["n_evals"]
        )["key"]
    )
    r = expand_jobs(load_exp_config("e1_rollout"), ["week3"])[0]
    core = {
        k: r[k]
        for k in (
            "exp",
            "task",
            "donor",
            "layer",
            "map",
            "n_windows",
            "horizon",
            "n_candidates",
            "seed",
        )
    }
    assert r["key"] == job_key(core)


def test_expand_counts_and_dedup():
    cfg = load_exp_config("e1_plan")
    assert len(expand_jobs(cfg, ["week3"])) == 3 * 2 * 2 * 10
    assert len(expand_jobs(cfg, ["week3_floors"])) == 3 * 2 * 2 * 4
    cfg["phases"].append(cfg["phases"][0] | {"name": "dup"})
    assert len(expand_jobs(cfg, ["week3", "dup"])) == 120


def test_cost_model_cem_fixed_mpc_bounded():
    cem = {"exp": "e1_plan", "task": "pusht", "planner": "cem", "donor": "dinov2", "n_evals": 5}
    lo, hi = sweep.job_seconds(cem)
    assert lo == hi == 5 * 196 + sweep.PER_PLAN_JOB_S
    lo, hi = sweep.job_seconds(cem | {"planner": "mpc_cem"})
    assert lo == 5 * 357 + sweep.PER_PLAN_JOB_S and hi == 5 * 5 * 196 + sweep.PER_PLAN_JOB_S


def test_build_skips_finished_runs_and_writes_array(tmp_path, monkeypatch):
    plan = sweep.build("e1_plan", ["week3"], results=tmp_path, cache_root=tmp_path / "cache")
    assert plan["n_done"] == 0 and len(plan["tasks"]) == 12  # grouped by task, donor, map
    j = plan["tasks"][0]["jobs"][0]
    d = tmp_path / "e1_plan" / "run1"
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump({"key": j["key"]}))
    (d / "metrics.json").write_text("{}")
    plan2 = sweep.build("e1_plan", ["week3"], results=tmp_path, cache_root=tmp_path / "cache")
    assert plan2["n_done"] == 1
    est = sweep.estimate(plan2, max_parallel=4)
    assert est["episodes"] == 595 and est["gpu_hours_high"] > 20
    folder = sweep.write_array(plan2, est, tmp_path / "sweeps")
    lines = (folder / "jobs.jsonl").read_text().splitlines()
    assert len(lines) == 12
    first = json.loads(lines[0])
    assert first["argvs"][0][0] == "pkw.run.e1_plan" and "--seed" in first["argvs"][0]
    assert len(json.loads((folder / "preps.jsonl").read_text().splitlines()[0])["argvs"]) == 1
    cmds = sweep.sbatch_commands(folder, plan2, est, 2, "P100")
    assert "--array=0-2%2" in cmds[0] and "--dependency=afterok:PREP_JOBID" in cmds[1]
    assert "--array=0-11%2" in cmds[1]


def test_submit_needs_a_human_yes(monkeypatch, capsys):
    monkeypatch.setattr(sweep, "write_array", lambda plan, est: __import__("pathlib").Path("/x"))
    called = []
    monkeypatch.setattr(sweep.subprocess, "run", lambda *a, **k: called.append(a))
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert sweep.main(["e1_plan", "--phase", "week3", "--submit"]) == 1
    assert not called
    assert "not submitting" in capsys.readouterr().out


def test_run_line_skips_already_run_and_continues(tmp_path, monkeypatch):
    import types

    calls = []

    def fake_main(argv):
        calls.append(argv)
        if "--seed" in argv and argv[argv.index("--seed") + 1] == "1":
            raise RuntimeError("config already ran on test; rule 4 allows one test run")
        return 0

    mod = types.ModuleType("fake_runner")
    mod.main = fake_main
    monkeypatch.setitem(__import__("sys").modules, "fake_runner", mod)
    f = tmp_path / "jobs.jsonl"
    f.write_text(
        json.dumps(
            {
                "argvs": [["fake_runner", "--seed", "1"], ["fake_runner", "--seed", "2"]],
                "names": ["a", "b"],
                "seconds_high": 1,
            }
        )
        + "\n"
    )
    assert sweep.run_line(str(f), 0, "/ck", "/data") == 0
    assert len(calls) == 2 and calls[1][-4:] == ["--ckpt-base", "/ck", "--data-dir", "/data"]


def _write_run(root, exp, name, d):
    p = root / exp / name
    p.mkdir(parents=True)
    (p / "metrics.json").write_text(json.dumps(d))
    (p / "config.yaml").write_text(yaml.safe_dump({"key": d.get("key", name)}))


def test_retention_paired_and_summary(tmp_path):
    for seed in (99, 100):
        _write_run(
            tmp_path,
            "e0",
            f"n{seed}",
            {"task": "pusht", "planner": "cem", "seed": seed, "n_successes": 4, "n_episodes": 5},
        )
        for donor, s in (("dinov3", 2), ("siglip2", 4)):
            _write_run(
                tmp_path,
                "e1_plan",
                f"{donor}{seed}",
                {
                    "key": f"{donor}{seed}",
                    "task": "pusht",
                    "donor": donor,
                    "layer": -1,
                    "map": "procrustes",
                    "planner": "cem",
                    "seed": seed,
                    "n_successes": s,
                    "n_episodes": 5,
                    "seconds_total": 1000,
                    "map_geometry": {"cka": 0.3 if donor == "dinov3" else 0.6},
                },
            )
    rows = summarize_plan("e1_plan", tmp_path)
    by = {r["donor"]: r for r in rows}
    assert by["dinov3"]["success"] == pytest.approx(0.4)
    assert by["dinov3"]["retention"] == pytest.approx(0.5)
    assert by["siglip2"]["retention"] == pytest.approx(1.0)
    assert by["dinov3"]["retention_paired"] is True
    assert by["dinov3"]["n_episodes"] == 10 and by["dinov3"]["seeds"] == "99 100"
    assert by["siglip2"]["retention_lo"] == pytest.approx(1.0)  # identical per seed
    assert geometry_vs_function(rows) == []  # needs 3 configs


def test_retention_unpaired_when_seeds_differ():
    r = retention_ci({1: (5, 10)}, {2: (8, 10)}, n_boot=2000)
    assert r["paired"] is False and r["retention"] == pytest.approx(0.625)
    assert r["lo"] < 0.625 < r["hi"]


def test_geometry_vs_function_spearman():
    rows = [
        {"task": "t", "planner": "cem", "retention": x, "geo_cka": x * 2}
        for x in (0.1, 0.5, 0.3, 0.9)
    ]
    out = geometry_vs_function(rows)
    assert out[0]["score"] == "cka" and out[0]["spearman"] == pytest.approx(1.0)


def test_prep_caches_only_the_layers_each_donor_uses(tmp_path):
    """Disk quota: a donor is cached at its own jobs' layers, not at every layer of the sweep."""
    from pkw.run.sweep import prep_argv, preps_for

    jobs = [
        {"task": "pusht", "donor": "dinov3", "layer": 6, "map": "ridge"},
        {"task": "pusht", "donor": "dinov3", "layer": -1, "map": "procrustes"},
        {"task": "pusht", "donor": "canvit", "layer": -1, "map": "ridge"},
    ]
    (p,) = preps_for(jobs, cache_root=tmp_path)
    for split in ("fit", "val"):
        assert sorted(p["missing"][split]["dinov3"]) == [-1, 6]
        assert p["missing"][split]["canvit"] == [-1]
    argv = prep_argv(p)
    pairs = argv[argv.index("--pairs") + 1 :]
    assert sorted(pairs) == ["canvit:-1:ridge", "dinov3:-1:procrustes", "dinov3:6:ridge"]


def test_prep_fits_canvas_donors_one_at_a_time_and_drops_their_caches(tmp_path, monkeypatch):
    """Disk quota: a t-glimpse canvas cache is deleted once its map is fitted, before the next."""
    import pkw.run.maps as maps
    import pkw.run.prep as prep

    monkeypatch.setattr(maps, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(maps, "RESULTS", tmp_path / "results")
    cf, mp = maps.cache_file, maps.map_path
    monkeypatch.setattr(maps, "cache_file", lambda d, L, e, s, root=None: cf(d, L, e, s, tmp_path))
    monkeypatch.setattr(maps, "map_path", lambda e, d, L, m, root=None: mp(e, d, L, m, tmp_path))
    calls = []

    def fake(a, triples):
        on_disk = sorted(p.parent.parent.parent.name for p in tmp_path.rglob("*.safetensors"))
        calls.append(([t[0] for t in triples], on_disk))
        for d, L, m in triples:
            for s in ("fit", "val"):
                f = maps.cache_file(d, L, a.task, s)
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"x")
            p = maps.map_path(a.task, d, L, m)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"m")

    monkeypatch.setattr(prep, "_cache_and_fit", fake)
    pairs = ["canvit:-1:ridge", "canvit_c2f_t2:-1:ridge", "canvit_c2f_t4:-1:ridge"]
    argv = ["--task", "pusht", "--donors", "x", "--maps", "ridge", "--pairs", *pairs]
    prep.main([*argv, "--ckpt-base", "c", "--data-dir", "d"])
    assert [c[0] for c in calls] == [["canvit"], ["canvit_c2f_t2"], ["canvit_c2f_t4"]]
    assert set(calls[2][1]) == {"canvit_vitb16"}  # t2's cache was gone before t4 was cached
    left = sorted(p.parent.parent.parent.name for p in tmp_path.rglob("*.safetensors"))
    assert left == ["canvit_vitb16", "canvit_vitb16"]  # S1's CanViT cache is kept (fit, val)
    calls.clear()
    prep.main([*argv, "--ckpt-base", "c", "--data-dir", "d"])
    assert [c[0] for c in calls] == [["canvit"]]  # canvas maps exist: nothing recached


def test_e2_summary_separates_t1_map_and_per_t_runs_from_config(tmp_path):
    """Regression (7 Dec): metrics.json lacked map_fit, so pilot t1-map runs were pooled with
    per-t runs at the same glimpse count. config.yaml has it."""
    import json

    import yaml

    from pkw.run.summary import summarize_plan

    fields = ("task", "donor", "layer", "map", "map_fit", "order", "n_glimpses", "mode", "planner")
    for i, (mf, succ) in enumerate([(None, 0), ("per_t", 4)]):
        d = tmp_path / "e2_glimpse" / f"run{i}"
        d.mkdir(parents=True)
        job = {
            "task": "pusht",
            "donor": "canvit",
            "layer": -1,
            "map": "ridge",
            "order": "c2f",
            "n_glimpses": 4,
            "mode": "fresh",
            "planner": "cem",
            "seed": 99,
            "key": f"k{i}",
        }
        if mf:
            job["map_fit"] = mf
        (d / "config.yaml").write_text(yaml.safe_dump(job))
        met = {k: v for k, v in job.items() if k != "map_fit"}
        (d / "metrics.json").write_text(json.dumps({**met, "n_successes": succ, "n_episodes": 5}))
    rows = summarize_plan("e2_glimpse", tmp_path, e0_root=tmp_path / "e0", group_fields=fields)
    by = {r["map_fit"]: r["n_successes"] for r in rows}
    assert by == {None: 0, "per_t": 4}


def test_paired_retention_point_uses_the_shared_native_seeds():
    """BUG-07: a 4-seed floor against a 10-seed native: point and interval over the same seeds."""
    nat = {s: (5, 5) if s < 4 else (0, 5) for s in range(10)}  # shared seeds all succeed
    r = retention_ci({0: (2, 5), 1: (2, 5), 2: (2, 5), 3: (2, 5)}, nat, n_boot=500)
    assert r["paired"] and abs(r["retention"] - 0.4) < 1e-12
    assert r["lo"] <= r["retention"] <= r["hi"]


def test_e2_summary_separates_per_frame_reruns_from_s5_runs(tmp_path):
    """Audit BUG-02 rerun (19 Dec): the per-frame runs share every field and seed with the S5
    shared-draw runs except ``viewpoints``, which only config.yaml carries."""
    import json

    import yaml

    from pkw.run.summary import E2_GROUP_FIELDS, summarize_plan

    for i, (vp, succ) in enumerate([(None, 1), ("per_frame", 3)]):
        d = tmp_path / "e2_glimpse" / f"run{i}"
        d.mkdir(parents=True)
        job = {
            "task": "pusht",
            "donor": "canvit",
            "layer": -1,
            "map": "ridge",
            "map_fit": "per_t",
            "order": "random",
            "n_glimpses": 2,
            "mode": "fresh",
            "planner": "cem",
            "seed": 104,
            "key": f"k{i}",
        }
        if vp:
            job["viewpoints"] = vp
        (d / "config.yaml").write_text(yaml.safe_dump(job))
        met = {k: v for k, v in job.items() if k != "viewpoints"}
        (d / "metrics.json").write_text(json.dumps({**met, "n_successes": succ, "n_episodes": 5}))
    rows = summarize_plan(
        "e2_glimpse", tmp_path, e0_root=tmp_path / "e0", group_fields=E2_GROUP_FIELDS
    )
    assert {r["viewpoints"]: r["n_successes"] for r in rows} == {None: 1, "per_frame": 3}
