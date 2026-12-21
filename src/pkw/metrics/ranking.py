"""Action ranking: does the swapped latent rank candidate plans the way the reference does?

Motivation (docs/LITERATURE.md, arXiv 2609.05461): closed-loop planning success can hide a
latent space that ranks actions badly, because replanning and easy goals forgive bad rankings.
So for each start/goal pair we score the same K candidate action sequences twice, once with the
swapped latent and once with a reference, and compare the two rankings.

Reference is either the native latent (does the swap preserve the planner's preferences?) or a
ground-truth cost from the simulator (does the latent rank actions correctly at all?).
"""

from __future__ import annotations

import torch
from torch import Tensor

from pkw.metrics.stats import bootstrap_ci, kendall_tau, spearman


def latent_goal_cost(z_final: Tensor, z_goal: Tensor) -> Tensor:
    """MSE between each candidate's predicted final latent [K, ...] and the goal latent [...].

    Matches DINO-WM's planning objective (lower is better)."""
    diff = z_final.to(torch.float64) - z_goal.to(torch.float64)
    return (diff**2).reshape(z_final.shape[0], -1).mean(1)


@torch.no_grad()
def action_ranking(cost: Tensor, cost_ref: Tensor, n_boot: int = 2000, seed: int = 0) -> dict:
    """cost, cost_ref: [E, K] costs (lower is better) of K candidates in E episodes.

    Returns per-episode means of
      spearman, kendall: rank agreement (1 same order, -1 reversed, 0 unrelated),
      top1_agree: both pick the same best candidate (chance 1 / K),
      regret: reference cost of the candidate `cost` picks, normalised per episode to
              (picked - best) / (worst - best); 0 is perfect; a random pick scores the mean
              normalised cost (0.5 only for symmetric cost spreads),
    plus a bootstrap interval over episodes for spearman and the counts E and K.
    """
    cost = torch.as_tensor(cost, dtype=torch.float64)
    cost_ref = torch.as_tensor(cost_ref, dtype=torch.float64)
    if cost.shape != cost_ref.shape or cost.dim() != 2:
        raise ValueError("cost and cost_ref must both be [episodes, candidates]")
    E, K = cost.shape
    rho = spearman(cost, cost_ref)
    tau = kendall_tau(cost, cost_ref)
    best = cost_ref.min(1).values
    worst = cost_ref.max(1).values
    span = worst - best
    # Audit BUG-05: argmin breaks ties toward candidate 0, which E1 always fills with the true
    # actions, so a constant (collapsed) cost scored top-1 = 1. Ties now share the pick: the
    # metrics average over every candidate tied at the minimum of ``cost``. An episode whose
    # reference cost is constant has no best candidate and is left out (NaN).
    tied = (cost == cost.min(1, keepdim=True).values).double()  # [E, K]
    w = tied / tied.sum(1, keepdim=True)
    is_best = (cost_ref == best[:, None]).double()
    norm = (cost_ref - best[:, None]) / span.clamp_min(1e-300)[:, None]
    valid = span > 0
    regret = torch.where(valid, (w * norm).sum(1), torch.nan)
    agree = torch.where(valid, (w * is_best).sum(1), torch.nan)
    return {
        "spearman": float(torch.nanmean(rho)),
        "spearman_ci": bootstrap_ci(rho, n_boot=n_boot, seed=seed),
        "kendall": float(torch.nanmean(tau)),
        "top1_agree": float(torch.nanmean(agree)),
        "regret": float(torch.nanmean(regret)),
        "episodes": E,
        "candidates": K,
        "chance_top1": 1 / K,
    }
