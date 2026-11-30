"""Run DINO-WM's own code (third_party/dino_wm) from the pkw environment, unmodified.

Three things stand between DINO-WM's ``plan.py`` and a Python 3.12 / torch >= 2.6 environment, and
this module handles each one without editing the submodule:

1. ``env/__init__.py`` imports PointMaze, which imports ``d4rl`` at module level. d4rl drags in
   mujoco-py and pybullet. When d4rl is not installed, a stub with ``offline_env.OfflineEnv`` is
   registered, so PushT and Wall plan normally; building a PointMaze env then fails loudly in
   gym's mujoco check, as it should.
2. Checkpoints are whole pickled modules, so ``torch.load`` needs ``weights_only=False``
   (``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1``). The encoder inside the pickle refers to the torch.hub
   ``dinov2`` package, so the hub repo is loaded once and put on ``sys.path`` before unpickling.
3. ``plan.py``'s ``main`` forces wandb on. ``run_plan`` composes the same Hydra config and calls
   ``plan.planning_main`` with wandb off.
"""

from __future__ import annotations

import json
import os
import sys
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DINO_WM_DIR = REPO / "third_party" / "dino_wm"


def _stub_d4rl() -> None:
    try:
        import d4rl  # noqa: F401

        return
    except ImportError:
        pass
    d4rl = types.ModuleType("d4rl")
    offline_env = types.ModuleType("d4rl.offline_env")

    class OfflineEnv:  # minimal base so maze_model.MazeEnv can be defined
        def __init__(self, *args, **kwargs):
            pass

    offline_env.OfflineEnv = OfflineEnv
    d4rl.offline_env = offline_env
    d4rl.__pkw_stub__ = True
    sys.modules["d4rl"] = d4rl
    sys.modules["d4rl.offline_env"] = offline_env


def _hub_dinov2_on_path() -> None:
    import torch

    torch.hub._validate_not_a_forked_repo = lambda a, b, c: True
    hub_repo = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    if not hub_repo.exists():
        torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")  # fetches the repo once
    if str(hub_repo) not in sys.path:
        sys.path.append(str(hub_repo))


def setup(dino_wm_dir: Path = DINO_WM_DIR) -> Path:
    """Make DINO-WM importable (``import plan``, ``import models``...). Returns its directory."""
    if not (dino_wm_dir / "plan.py").exists():
        raise FileNotFoundError(f"{dino_wm_dir} has no plan.py: run `git submodule update --init`")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    os.environ.setdefault("WANDB_MODE", "disabled")
    if str(dino_wm_dir) not in sys.path:
        sys.path.insert(0, str(dino_wm_dir))
    _stub_d4rl()
    _hub_dinov2_on_path()
    return dino_wm_dir


def compose_plan_cfg(config_name: str, overrides: list[str]) -> dict:
    """The plan config ``plan.py --config-name <config_name> <overrides>`` would see, as a dict."""
    from hydra import compose, initialize_config_dir

    d = setup()
    import custom_resolvers  # noqa: F401  (registers replace_slash)
    from utils import cfg_to_dict

    with initialize_config_dir(config_dir=str(d / "conf"), version_base=None):
        cfg = compose(config_name=config_name, overrides=overrides)
    return cfg_to_dict(cfg)


def run_plan(config_name: str, overrides: list[str], out_dir: Path, encoder=None) -> dict:
    """Run DINO-WM planning exactly as ``plan.py`` does, writing its outputs in ``out_dir``.

    ``encoder``: optional module (``pkw.wm.adapter.SwappedEncoder``) installed in place of the
    checkpoint's DINOv2 encoder right after loading, with ``adapter.swap_encoder``'s rules. Every
    image the planner encodes (start, goal, MPC re-observations) then goes through it.

    Returns ``{"logs": <final_eval logs>, "seconds": wall time of planning_main, "cfg": ...}``.
    """
    cfg_dict = compose_plan_cfg(config_name, overrides)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict["saved_folder"] = str(out_dir)
    cfg_dict["wandb_logging"] = False
    import plan  # DINO-WM's plan.py

    orig_load = plan.load_model
    if encoder is not None:
        def load_swapped(*args, **kwargs):
            model = orig_load(*args, **kwargs)
            from pkw.wm.adapter import _identity

            model.encoder, model.encoder_transform = encoder, _identity
            return model

        plan.load_model = load_swapped
    cwd = os.getcwd()
    os.chdir(out_dir)  # plan.py writes logs.json, plan_targets.pkl and videos in the cwd
    try:
        t0 = time.time()
        logs = plan.planning_main(cfg_dict)
        seconds = time.time() - t0
    finally:
        os.chdir(cwd)
        plan.load_model = orig_load
    (out_dir / "plan_cfg.json").write_text(json.dumps(cfg_dict, indent=2, default=str))
    return {"logs": logs, "seconds": seconds, "cfg": cfg_dict}
