"""Run DINO-WM's own code (third_party/dino_wm) from the pkw environment, unmodified.

Four things stand between DINO-WM's ``plan.py`` and a Python 3.12 / torch >= 2.6 environment, and
this module handles each one without editing the submodule:

1. ``env/__init__.py`` imports PointMaze, which imports ``gym.envs.mujoco`` (raises without
   mujoco_py) and ``d4rl`` at module level. When they are not installed, stubs are registered so
   PushT and Wall plan normally; building a PointMaze env then fails loudly, as it should.
2. Checkpoints are whole pickled modules, so ``torch.load`` needs ``weights_only=False``
   (``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1``). The encoder inside the pickle refers to the torch.hub
   ``dinov2`` package, so the hub repo is loaded once and put on ``sys.path`` before unpickling.
3. DINO-WM's predictor attention is run in batch chunks (same function, less memory) so CEM's
   300 samples fit on a 16 GB P100; ``PKW_ATTN_CHUNK=0`` turns that off.
4. ``plan.py``'s ``main`` forces wandb on. ``run_plan`` composes the same Hydra config and calls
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


def _stub_mujoco_py() -> None:
    """gym 0.23's mujoco package raises at import without mujoco_py; PointMaze imports it.

    The stub only lets the import succeed: building a MuJoCo env with it fails on first use.
    """
    import importlib.util

    if "mujoco_py" in sys.modules:
        return
    # The real mujoco-py is used only when its runtime env is set (scripts/cluster/e0.sh does it
    # for PointMaze): importing it without that env raises, even for PushT and Wall.
    if os.environ.get("MUJOCO_PY_NVIDIA_LIB") and importlib.util.find_spec("mujoco_py"):
        return
    m = types.ModuleType("mujoco_py")

    def _missing(*args, **kwargs):
        raise ImportError("mujoco_py is not installed: PointMaze needs it (docs/cluster.md)")

    def _getattr(name: str):
        if name.startswith("__"):
            raise AttributeError(name)
        return _missing  # any public attribute is a function that raises

    m.__getattr__ = _getattr
    m.__pkw_stub__ = True
    sys.modules["mujoco_py"] = m


ATTN_CHUNK = int(os.environ.get("PKW_ATTN_CHUNK", "64"))


def _chunk_predictor_attention(chunk: int = ATTN_CHUNK) -> None:
    """Run DINO-WM's predictor attention in batch chunks, so CEM fits in 16 GB.

    ``models.vit.Attention`` materializes ``[B, 16, 588, 588]`` scores; CEM rolls out 300 samples
    at once (6.2 GB per layer on top of the rest), which overflows a P100. Each sample's
    attention is independent of the others, so splitting the batch computes exactly the same
    function. ``chunk <= 0`` turns it off.
    """
    import models.vit as vit

    if chunk <= 0 or getattr(vit.Attention.forward, "__pkw_chunked__", False):
        return
    orig = vit.Attention.forward

    def forward(self, x):
        if x.shape[0] <= chunk:
            return orig(self, x)
        import torch

        return torch.cat([orig(self, xc) for xc in x.split(chunk, dim=0)], dim=0)

    forward.__pkw_chunked__ = True
    vit.Attention.forward = forward


def _hub_dinov2_on_path() -> None:
    import torch

    torch.hub._validate_not_a_forked_repo = lambda a, b, c: True
    hub_repo = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    if not hub_repo.exists():
        torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")  # fetches the repo once
    if str(hub_repo) not in sys.path:
        sys.path.append(str(hub_repo))


def setup(dino_wm_dir: Path = DINO_WM_DIR, hub: bool = True) -> Path:
    """Make DINO-WM importable (``import plan``, ``import models``...). Returns its directory."""
    if not (dino_wm_dir / "plan.py").exists():
        raise FileNotFoundError(f"{dino_wm_dir} has no plan.py: run `git submodule update --init`")
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    os.environ.setdefault("WANDB_MODE", "disabled")
    if str(dino_wm_dir) not in sys.path:
        sys.path.insert(0, str(dino_wm_dir))
    _stub_mujoco_py()
    _stub_d4rl()
    _chunk_predictor_attention()
    if hub:  # needed before unpickling a checkpoint
        _hub_dinov2_on_path()
    return dino_wm_dir


def compose_plan_cfg(config_name: str, overrides: list[str]) -> dict:
    """The plan config ``plan.py --config-name <config_name> <overrides>`` would see, as a dict."""
    from hydra import compose, initialize_config_dir

    d = setup(hub=False)
    import custom_resolvers  # noqa: F401  (registers replace_slash)
    from utils import cfg_to_dict

    with initialize_config_dir(config_dir=str(d / "conf"), version_base=None):
        cfg = compose(config_name=config_name, overrides=overrides)
    return cfg_to_dict(cfg)


def run_plan(
    config_name: str, overrides: list[str], out_dir: Path, encoder=None, dedup: bool = True
) -> dict:
    """Run DINO-WM planning exactly as ``plan.py`` does, writing its outputs in ``out_dir``.

    ``encoder``: optional module (``pkw.wm.adapter.SwappedEncoder``) installed in place of the
    checkpoint's DINOv2 encoder right after loading, with ``adapter.swap_encoder``'s rules. Every
    image the planner encodes (start, goal, MPC re-observations) then goes through it.
    ``dedup``: wrap the native encoder in ``DedupEncoder`` (a swapped one always is), so CEM's
    300 identical copies of the start frame are encoded once.

    Returns ``{"logs": <final_eval logs>, "seconds": wall time of planning_main, "cfg": ...}``.
    """
    cfg_dict = compose_plan_cfg(config_name, overrides)
    setup()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dict["saved_folder"] = str(out_dir)
    cfg_dict["wandb_logging"] = False
    import plan  # DINO-WM's plan.py

    from pkw.wm.adapter import DedupEncoder, _identity

    orig_load = plan.load_model

    def load_patched(*args, **kwargs):
        model = orig_load(*args, **kwargs)
        if encoder is not None:
            model.encoder, model.encoder_transform = DedupEncoder(encoder), _identity
        elif dedup:
            model.encoder = DedupEncoder(model.encoder)
        return model

    plan.load_model = load_patched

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
