"""Smoke test for PointMaze on the cluster: build the env, reset, render.

Run by scripts/cluster/setup_mujoco.sh once mujoco-py is built.
"""

import numpy as np

from pkw.wm.dinowm import setup

setup(hub=False)
import env  # noqa: E402,F401  (DINO-WM's env package registers point_maze)
import gym  # noqa: E402

e = gym.make("point_maze")
obs = e.reset()
first = obs[0] if isinstance(obs, tuple) else obs
print("reset", {k: getattr(v, "shape", None) for k, v in first.items()})
img = np.asarray(e.render(mode="rgb_array"))
print("render", img.shape, img.dtype, float(img.mean()))
print("MAZE_OK")
