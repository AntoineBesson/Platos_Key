"""metrics (S2): geometry, map fit, rollout errors, action ranking and statistics helpers."""

from pkw.metrics.geometry import linear_cka, mknn, relative_residual, retrieval_top1
from pkw.metrics.ranking import action_ranking, latent_goal_cost
from pkw.metrics.rollout import rollout_errors
from pkw.metrics.stats import bootstrap_ci, kendall_tau, rankdata, retention, spearman

__all__ = [
    "action_ranking",
    "bootstrap_ci",
    "kendall_tau",
    "latent_goal_cost",
    "linear_cka",
    "mknn",
    "rankdata",
    "relative_residual",
    "retention",
    "retrieval_top1",
    "rollout_errors",
    "spearman",
]
