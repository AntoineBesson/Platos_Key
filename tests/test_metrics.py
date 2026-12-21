"""Known-answer tests for pkw.metrics."""

import math

import pytest
import torch

from pkw.metrics import (
    action_ranking,
    bootstrap_ci,
    kendall_tau,
    latent_goal_cost,
    linear_cka,
    mknn,
    relative_residual,
    retention,
    retrieval_top1,
    rollout_errors,
    spearman,
)
from pkw.types import TokenGrid


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def rand_orth(d, g):
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    return q


# ---------------------------------------------------------------- retrieval


def test_retrieval_identity_is_perfect_and_reports_gallery():
    X = torch.randn(300, 16, generator=gen(0))
    r = retrieval_top1(X, X, chunk=64)
    assert r == {"top1": 1.0, "gallery": 300, "chance": 1 / 300}


def test_retrieval_cyclic_shift_is_zero_and_random_is_chance():
    X = torch.randn(200, 16, generator=gen(1))
    assert retrieval_top1(X, X.roll(1, 0))["top1"] == 0.0
    g = gen(2)
    accs = [retrieval_top1(torch.randn(200, 16, generator=g), X)["top1"] for _ in range(20)]
    assert abs(sum(accs) / len(accs) - 1 / 200) < 0.01


def test_retrieval_is_rotation_invariant_on_both_sides():
    g = gen(3)
    X = torch.randn(150, 12, generator=g, dtype=torch.float64)
    Q = rand_orth(12, g)
    noisy = X + 0.3 * torch.randn(150, 12, generator=g, dtype=torch.float64)
    a = retrieval_top1(noisy, X)["top1"]
    assert retrieval_top1(noisy @ Q, X @ Q)["top1"] == a


# ---------------------------------------------------------------- mKNN


def test_mknn_known_values():
    g = gen(4)
    A = torch.randn(400, 20, generator=g, dtype=torch.float64)
    assert mknn(A, A, k=10) == 1.0
    # rotation and isotropic scale leave cosine neighbourhoods unchanged
    assert mknn(A, 3.0 * A @ rand_orth(20, g), k=10) == pytest.approx(1.0)
    # independent spaces: expected overlap is k / (n - 1)
    B = torch.randn(400, 20, generator=g, dtype=torch.float64)
    assert abs(mknn(A, B, k=10) - 10 / 399) < 0.01


def test_mknn_hand_example():
    # 1-D points; with k=1 each point's nearest neighbour (cosine after centering is sign,
    # so use euclidean on unit vectors in 2-D at fixed angles).
    ang_a = torch.tensor([0.0, 0.1, 1.0, 1.1])
    ang_b = torch.tensor([0.0, 1.0, 0.1, 1.1])  # pairs swapped: (0,2) and (1,3)
    A = torch.stack([ang_a.cos(), ang_a.sin()], 1)
    B = torch.stack([ang_b.cos(), ang_b.sin()], 1)
    # nn in A: 0->1, 1->0, 2->3, 3->2 ; nn in B: 0->2, 1->3, 2->0, 3->1 ; no overlap
    assert mknn(A, B, k=1) == 0.0
    assert mknn(A, A, k=1) == 1.0


# ---------------------------------------------------------------- CKA


def _cka_kernel(X, Y):
    """Reference: HSIC with n x n linear kernels (Kornblith et al. 2019)."""
    n = X.shape[0]
    H = torch.eye(n, dtype=X.dtype) - 1.0 / n
    K, L = H @ X @ X.T @ H, H @ Y @ Y.T @ H
    return float((K * L).sum() / ((K * K).sum().sqrt() * (L * L).sum().sqrt()))


def test_cka_matches_kernel_definition_and_invariances():
    g = gen(5)
    X = torch.randn(120, 15, generator=g, dtype=torch.float64)
    Y = X[:, :8] @ torch.randn(8, 9, generator=g, dtype=torch.float64) + 0.5 * torch.randn(
        120, 9, generator=g, dtype=torch.float64
    )
    ref = _cka_kernel(X, Y)
    assert linear_cka(X, Y, chunk=17) == pytest.approx(ref, abs=1e-10)
    assert linear_cka(X, X) == pytest.approx(1.0, abs=1e-12)
    Q = rand_orth(15, g)
    assert linear_cka(2.0 * X @ Q + 1.0, Y) == pytest.approx(ref, abs=1e-10)
    Z = torch.randn(120, 9, generator=g, dtype=torch.float64)
    assert linear_cka(X, Z) < 0.3


# ---------------------------------------------------------------- residual and rollouts


def test_relative_residual_known_values():
    Y = torch.randn(100, 5, generator=gen(6))
    assert relative_residual(Y, Y) == 0.0
    assert relative_residual(Y.mean(0).expand_as(Y), Y) == pytest.approx(1.0)
    Yc = Y - Y.mean(0)
    assert relative_residual(Y.mean(0) - Yc, Y) == pytest.approx(2.0)


def test_rollout_errors_per_horizon():
    g = gen(7)
    B, H, W, D, steps = 3, 2, 2, 4, 3
    native = [torch.randn(B, H, W, D, generator=g) for _ in range(steps)]
    out = rollout_errors(native, native)
    assert out["horizon"] == [1, 2, 3]
    assert out["cos"] == pytest.approx([1.0] * steps) and out["mse"] == [0.0] * steps
    # horizon k: prediction = -target (cos -1) and +k offset (mse grows)
    pred = [TokenGrid(-t, None, "x", -1) for t in native]
    out = rollout_errors(pred, [TokenGrid(t, None, "y", -1) for t in native])
    assert out["cos"] == pytest.approx([-1.0] * steps)
    assert out["mse"] == pytest.approx([float((4 * t * t).mean()) for t in native], rel=1e-5)
    assert len(out["cos_per_sample"]) == steps and len(out["cos_per_sample"][0]) == B
    with pytest.raises(ValueError):
        rollout_errors(native[:2], native)


# ---------------------------------------------------------------- action ranking


def test_action_ranking_identical_and_reversed():
    g = gen(8)
    c = torch.rand(50, 16, generator=g)
    same = action_ranking(c, c)
    assert same["spearman"] == pytest.approx(1.0) and same["kendall"] == pytest.approx(1.0)
    assert same["top1_agree"] == 1.0 and same["regret"] == 0.0
    assert same["episodes"] == 50 and same["candidates"] == 16 and same["chance_top1"] == 1 / 16
    rev = action_ranking(-c, c)
    assert rev["spearman"] == pytest.approx(-1.0) and rev["kendall"] == pytest.approx(-1.0)
    assert rev["top1_agree"] == 0.0 and rev["regret"] == pytest.approx(1.0)


def test_action_ranking_random_is_chance_and_monotone_invariant():
    g = gen(9)
    ref = torch.rand(2000, 8, generator=g)
    r = action_ranking(torch.rand(2000, 8, generator=g), ref)
    assert abs(r["spearman"]) < 0.03 and abs(r["top1_agree"] - 1 / 8) < 0.03
    assert abs(r["regret"] - 0.5) < 0.05
    # a monotone transform of the costs keeps the ranking
    assert action_ranking(ref.exp() * 3 + 1, ref)["spearman"] == pytest.approx(1.0)
    assert set(r["spearman_ci"]) == {"mean", "lo", "hi", "n"}


def test_latent_goal_cost_ranks_closest_first():
    goal = torch.zeros(2, 2, 4)
    z = torch.stack([torch.full((2, 2, 4), v) for v in (3.0, 0.5, -1.0)])
    cost = latent_goal_cost(z, goal)
    assert cost.tolist() == pytest.approx([9.0, 0.25, 1.0])


# ---------------------------------------------------------------- stats


def test_spearman_and_kendall_hand_values():
    a = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    b = torch.tensor([2.0, 1.0, 4.0, 3.0, 5.0])
    # d = [1,1,1,1,0], rho = 1 - 6*4 / (5*24) = 0.8 ; tau = (8 - 2) / 10 = 0.6
    assert spearman(a, b) == pytest.approx(0.8)
    assert kendall_tau(a, b) == pytest.approx(0.6)
    # ties: average ranks
    assert spearman(torch.tensor([1.0, 1.0, 2.0]), torch.tensor([1.0, 2.0, 3.0])) == pytest.approx(
        math.sqrt(3) / 2
    )
    assert math.isnan(spearman(torch.ones(4), torch.arange(4.0)))


def test_bootstrap_ci():
    v = torch.tensor([0.0, 1.0] * 50)
    ci = bootstrap_ci(v, n_boot=2000, seed=0)
    assert ci["n"] == 100 and ci["mean"] == 0.5
    assert 0.38 < ci["lo"] < 0.45 and 0.55 < ci["hi"] < 0.62
    assert bootstrap_ci(v, n_boot=2000, seed=0) == ci
    const = bootstrap_ci(torch.full((10,), 0.3))
    assert const["lo"] == pytest.approx(0.3) and const["hi"] == pytest.approx(0.3)


def test_retention():
    assert retention(0.42, 0.84) == 0.5
    assert math.isnan(retention(0.1, 0.0))


# -- audit fixes (17 Dec 2026) --------------------------------------------------------------


def test_action_ranking_constant_cost_scores_chance_not_perfect():
    """BUG-05: a constant cost ties every candidate; top-1 must be 1/K, not 1 (candidate 0)."""
    from pkw.metrics.ranking import action_ranking

    g = torch.Generator().manual_seed(0)
    ref = torch.rand(50, 16, generator=g, dtype=torch.float64)
    ref[:, 0] = -1.0  # the true actions are best, as in E1
    r = action_ranking(torch.ones(50, 16, dtype=torch.float64), ref)
    assert abs(r["top1_agree"] - 1 / 16) < 1e-12
    expect = float(
        (
            (ref - ref.min(1, keepdim=True).values)
            / (ref.max(1).values - ref.min(1).values)[:, None]
        ).mean()
    )
    assert abs(r["regret"] - expect) < 1e-12
    flat = action_ranking(ref, torch.ones(50, 16, dtype=torch.float64))
    assert math.isnan(flat["top1_agree"]) and math.isnan(flat["regret"])


def test_rankdata_nan_row_gives_nan_spearman():
    """BUG-06: a NaN used to rank 0.5, ahead of the minimum."""
    from pkw.metrics.stats import rankdata, spearman

    assert torch.isnan(rankdata(torch.tensor([1.0, 2.0, float("nan")]))).all()
    assert math.isnan(
        spearman(torch.tensor([1.0, 2.0, float("nan")]), torch.tensor([1.0, 2.0, 3.0]))
    )
    rows = spearman(
        torch.tensor([[1.0, 2.0, 3.0], [1.0, float("nan"), 3.0]]),
        torch.tensor([[1.0, 2.0, 3.0]] * 2),
    )
    assert abs(float(rows[0]) - 1.0) < 1e-6 and torch.isnan(rows[1])


def test_ratio_of_means_known_answer():
    from pkw.metrics.stats import ratio_of_means_ci

    num = torch.tensor([2.0, 4.0, 6.0, 8.0])
    den = torch.tensor([1.0, 2.0, 3.0, 0.0])  # a zero window would blow up a mean of ratios
    r = ratio_of_means_ci(num, den, n_boot=500)
    assert abs(r["mean"] - 20 / 6) < 1e-12 and r["n"] == 4


def test_bootstrap_ci_drops_inf():
    from pkw.metrics.stats import bootstrap_ci

    r = bootstrap_ci(torch.tensor([1.0, 2.0, float("inf"), float("nan")]), n_boot=200)
    assert r["n"] == 2 and r["mean"] == 1.5
