"""Synthetic known-answer tests for every map in pkw.align (CLAUDE.md rule 7)."""

import pytest
import torch

from pkw.align import (
    MLP,
    CrossStats,
    LearnedLinear,
    PCAProcrustes,
    ProcrustesScale,
    RandomOrthogonal,
    Ridge,
    ShuffledProcrustes,
    apply_to_grid,
    grid_to_pairs,
    load_map,
    select_ridge_alpha,
)
from pkw.metrics import relative_residual, retrieval_top1
from pkw.types import LatentMap, TokenGrid

TOL = 1e-4


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def rand_semi_orthogonal(d_s, d_t, g):
    """d_s x d_t with orthonormal columns (d_s >= d_t) or orthonormal rows (d_s < d_t)."""
    a = torch.randn(max(d_s, d_t), min(d_s, d_t), generator=g, dtype=torch.float64)
    q, _ = torch.linalg.qr(a)
    return q if d_s >= d_t else q.T


def aniso_x(n, d, g):
    """Correlated, anisotropic, off-center data: harder than iid Gaussian."""
    mix = torch.randn(d, d, generator=g, dtype=torch.float64) * torch.logspace(0, -1, d)[:, None]
    return torch.randn(n, d, generator=g, dtype=torch.float64) @ mix + 3.0


def whitened_x(n, d, g):
    """Centered columns with X~^T X~ = n I exactly."""
    a = torch.randn(n, d, generator=g, dtype=torch.float64)
    a = a - a.mean(0)
    q, _ = torch.linalg.qr(a)
    return q * n**0.5 + 1.5


# ---------------------------------------------------------------- Procrustes + scale


@pytest.mark.parametrize("d_s,d_t", [(32, 32), (24, 40)])
def test_procrustes_recovers_rotation_and_scale_general_x(d_s, d_t):
    g = gen(1)
    R = rand_semi_orthogonal(d_s, d_t, g)
    s, b = 2.5, torch.randn(d_t, generator=g, dtype=torch.float64)
    X = aniso_x(3000, d_s, g)
    Y = s * X @ R + b
    m = ProcrustesScale().fit(X, Y)
    assert (m.R.double() - R).abs().max() < TOL
    assert abs(m.scale - s) < TOL
    assert abs(m.diag["scale_lstsq"] - s) < TOL
    assert abs(m.diag["scale_hazy"] - s) < TOL  # equal to the Hazy scale when d_s <= d_t
    Xt = aniso_x(500, d_s, gen(2))
    assert relative_residual(m(Xt), s * Xt @ R + b) < TOL


def test_procrustes_recovers_when_donor_is_wider():
    """d_s > d_t: R has orthonormal columns. Exact recovery needs X~^T X~ to leave range(R)
    invariant; whitened X makes that true. The Hazy scale is then off by sqrt(d_t / d_s)."""
    g = gen(3)
    d_s, d_t = 48, 20
    R = rand_semi_orthogonal(d_s, d_t, g)
    s, b = 0.7, torch.randn(d_t, generator=g, dtype=torch.float64)
    X = whitened_x(2000, d_s, g)
    Y = s * X @ R + b
    m = ProcrustesScale().fit(X, Y)
    assert (m.R.double() - R).abs().max() < TOL
    assert abs(m.scale - s) < TOL
    assert abs(m.diag["scale_lstsq"] - s) < TOL
    assert abs(m.diag["scale_hazy"] - s * (d_t / d_s) ** 0.5) < TOL
    hazy = ProcrustesScale(scale="hazy").fit(X, Y)
    assert abs(hazy.scale - s * (d_t / d_s) ** 0.5) < TOL


def test_procrustes_R_is_semi_orthogonal():
    g = gen(4)
    for d_s, d_t in [(30, 12), (12, 30)]:
        X, Y = aniso_x(400, d_s, g), aniso_x(400, d_t, g)
        R = ProcrustesScale().fit(X, Y).R.double()
        eye = torch.eye(min(d_s, d_t), dtype=torch.float64)
        gram = R.T @ R if d_s >= d_t else R @ R.T
        assert (gram - eye).abs().max() < 1e-5


def test_chunked_fit_matches_one_shot():
    g = gen(5)
    X, Y = aniso_x(1000, 16, g), aniso_x(1000, 12, g)
    a = ProcrustesScale().fit(X, Y, chunk=97)
    b = ProcrustesScale().fit(X, Y, chunk=10_000)
    assert (a.W - b.W).abs().max() < 1e-6
    st = CrossStats.from_chunks((X[i : i + 33], Y[i : i + 33]) for i in range(0, 1000, 33))
    c = ProcrustesScale().fit_stats(st)
    assert (a.W - c.W).abs().max() < 1e-6


def test_crossstats_centering_matches_direct():
    g = gen(6)
    X, Y = aniso_x(300, 7, g), aniso_x(300, 5, g)
    st = CrossStats.from_tensors(X, Y, chunk=50)
    Xc, Yc = X - X.mean(0), Y - Y.mean(0)
    assert torch.allclose(st.cross(), Xc.T @ Yc, atol=1e-8)
    assert torch.allclose(st.gram_x(), Xc.T @ Xc, atol=1e-8)
    assert torch.allclose(st.fro2_y(), (Yc**2).sum(), atol=1e-8)


# ---------------------------------------------------------------- PCA-k


def test_pca_procrustes_recovers_low_rank_map():
    g = gen(7)
    k, d_s, d_t, n = 6, 40, 30, 2000
    A = rand_semi_orthogonal(k, d_s, g)  # k x d_s, orthonormal rows
    B = rand_semi_orthogonal(k, d_t, g)
    Q = rand_semi_orthogonal(k, k, g)
    Z = torch.randn(n, k, generator=g, dtype=torch.float64) * torch.linspace(3, 1, k)
    s, b = 1.7, torch.randn(d_t, generator=g, dtype=torch.float64)
    X = Z @ A + 0.5
    Y = s * Z @ Q @ B + b
    m = PCAProcrustes(k).fit(X, Y)
    Zt = torch.randn(300, k, generator=gen(8), dtype=torch.float64)
    assert relative_residual(m(Zt @ A + 0.5), s * Zt @ Q @ B + b) < TOL
    assert abs(m.scale - s) < TOL


def test_pca_full_rank_equals_procrustes():
    g = gen(9)
    X, Y = aniso_x(800, 10, g), aniso_x(800, 10, g)
    a = PCAProcrustes(10).fit(X, Y)
    b = ProcrustesScale().fit(X, Y)
    assert (a.W - b.W).abs().max() < 1e-4


# ---------------------------------------------------------------- ridge


def test_ridge_recovers_general_affine_map():
    g = gen(10)
    W = torch.randn(20, 15, generator=g, dtype=torch.float64)
    b = torch.randn(15, generator=g, dtype=torch.float64)
    X = aniso_x(1500, 20, g)
    m = Ridge(alpha=1e-10).fit(X, X @ W + b)
    assert (m.W.double() - W).abs().max() < TOL
    Xt = aniso_x(200, 20, gen(11))
    assert relative_residual(m(Xt), Xt @ W + b) < TOL


def test_ridge_huge_alpha_predicts_mean():
    g = gen(12)
    X, Y = aniso_x(500, 8, g), aniso_x(500, 6, g)
    m = Ridge(alpha=1e12).fit(X, Y)
    assert (m(X) - Y.mean(0)).abs().max() < 1e-4


def test_ridge_alpha_selected_on_val():
    g = gen(13)
    d = 60
    W = torch.randn(d, 10, generator=g, dtype=torch.float64)

    def mk(n, noise):
        X = torch.randn(n, d, generator=g, dtype=torch.float64)
        return X, X @ W + noise * torch.randn(n, 10, generator=g, dtype=torch.float64)

    alphas = [1e-6, 1e-2, 1, 10, 100, 1e3, 1e4]
    clean_fit, clean_val = mk(500, 0.0), mk(200, 0.0)
    m, scores = select_ridge_alpha(*clean_fit, *clean_val, alphas)
    assert m.alpha == 1e-6 and len(scores) == len(alphas)
    noisy_fit, noisy_val = mk(70, 8.0), mk(500, 8.0)  # n barely above d, heavy noise
    m2, scores = select_ridge_alpha(*noisy_fit, *noisy_val, alphas)
    # optimum is near alpha = sigma^2 d / (||W||^2 n_fit / d_out) ~ 1 here
    assert m2.alpha >= 1 and scores[m2.alpha] < 0.8 * scores[1e-6]


# ---------------------------------------------------------------- learned maps


def test_learned_linear_converges_to_known_map():
    g = gen(14)
    W = torch.randn(16, 12, generator=g) / 4
    b = torch.randn(12, generator=g)
    X = torch.randn(4000, 16, generator=g)
    m = LearnedLinear(epochs=40, lr=1e-2, batch_size=256, seed=0).fit(X, X @ W + b)
    Xt = torch.randn(500, 16, generator=gen(15))
    assert relative_residual(m(Xt), Xt @ W + b) < 1e-3


def test_mlp_beats_ridge_on_nonlinear_target():
    g = gen(16)
    W1 = torch.randn(8, 8, generator=g)
    f = lambda X: torch.tanh(X @ W1) ** 2  # noqa: E731
    X, Xt = torch.randn(4000, 8, generator=g), torch.randn(1000, 8, generator=g)
    mlp = MLP(hidden=256, epochs=60, lr=3e-3, batch_size=128, seed=0).fit(X, f(X))
    ridge = Ridge(alpha=1e-3).fit(X, f(X))
    r_mlp, r_ridge = relative_residual(mlp(Xt), f(Xt)), relative_residual(ridge(Xt), f(Xt))
    assert r_ridge > 0.8 and r_mlp < 0.5


def test_learned_maps_are_seeded():
    X, Y = torch.randn(300, 6, generator=gen(17)), torch.randn(300, 4, generator=gen(18))
    for cls in (LearnedLinear, MLP):
        a, b = cls(epochs=3, seed=1).fit(X, Y), cls(epochs=3, seed=1).fit(X, Y)
        assert torch.equal(a(X), b(X))


# ---------------------------------------------------------------- controls


def related_pair(n, d_s, d_t, noise, seed, n_test=0):
    """Y = 2 X R + noise. Returns fit pairs and, if n_test, held-out pairs with the same R."""
    g = gen(seed)
    R = rand_semi_orthogonal(d_s, d_t, g)
    X = aniso_x(n + n_test, d_s, g)
    Y = 2.0 * X @ R + noise * torch.randn(n + n_test, d_t, generator=g, dtype=torch.float64)
    return X[:n], Y[:n], X[n:], Y[n:]


def test_controls_score_near_chance_while_real_fit_does_not():
    X, Y, Xt, Yt = related_pair(2000, 32, 24, 0.3, 19, n_test=400)
    gallery = Xt.shape[0]
    chance = 1 / gallery
    real = retrieval_top1(ProcrustesScale().fit(X, Y)(Xt), Yt)
    assert real["gallery"] == gallery and real["top1"] > 0.5
    for m in (RandomOrthogonal(seed=0), ShuffledProcrustes(seed=0)):
        r = retrieval_top1(m.fit(X, Y)(Xt), Yt)["top1"]
        assert r < 5 * chance + 0.01, (m.name, r)
        assert relative_residual(m(Xt), Yt) > 0.9


def test_random_orthogonal_has_procrustes_scale_and_means():
    X, Y, _, _ = related_pair(1000, 20, 30, 0.1, 20)
    ro, pr = RandomOrthogonal(seed=3).fit(X, Y), ProcrustesScale().fit(X, Y)
    assert abs(ro.scale - pr.scale) < 1e-5
    assert torch.allclose(ro.mu_y, pr.mu_y)
    R = ro.R.double()
    assert (R @ R.T - torch.eye(20, dtype=torch.float64)).abs().max() < 1e-5


def test_shuffled_by_frame_keeps_positions():
    """Frame-level shuffle pairs patch (i, j) of frame a with patch (i, j) of frame b."""
    tokens = 16
    X, Y, _, _ = related_pair(tokens * 50, 12, 12, 0.0, 21)
    m = ShuffledProcrustes(seed=0, group_size=tokens).fit(X, Y)
    assert m.diag["group_size"] == tokens
    with pytest.raises(ValueError):
        ShuffledProcrustes(group_size=7).fit(X, Y)


# ---------------------------------------------------------------- plumbing


ALL = [
    lambda: ProcrustesScale(),
    lambda: PCAProcrustes(4),
    lambda: Ridge(alpha=1.0),
    lambda: LearnedLinear(epochs=2),
    lambda: MLP(hidden=16, epochs=2),
    lambda: RandomOrthogonal(seed=0),
    lambda: ShuffledProcrustes(seed=0),
]


@pytest.mark.parametrize("make", ALL)
def test_contract_shapes_dtype_and_roundtrip(make):
    X, Y = torch.randn(256, 10, generator=gen(22)), torch.randn(256, 7, generator=gen(23))
    m = make().fit(X, Y)
    assert isinstance(m, LatentMap)
    z = torch.randn(2, 4, 4, 10, generator=gen(24)).half()
    out = m(z)
    assert out.shape == (2, 4, 4, 7) and out.dtype == torch.float32
    m2 = load_map(m.state_dict())
    assert m2.name == m.name
    assert torch.allclose(m2(z), out, atol=1e-6)


def test_grid_pairs_and_apply():
    d = TokenGrid(torch.randn(3, 4, 5, 10), None, "donor", 6)
    r = TokenGrid(torch.randn(3, 4, 5, 7), torch.randn(3, 7), "dinov2", -1)
    X, Y = grid_to_pairs(d, r)
    assert X.shape == (60, 10) and Y.shape == (60, 7)
    m = Ridge(alpha=1.0).fit(X, Y)
    out = apply_to_grid(m, d)
    assert out.tokens.shape == (3, 4, 5, 7) and out.cls is None
    assert out.model_id == "donor->ridge" and out.layer == 6
    bad = TokenGrid(torch.randn(3, 4, 4, 7), None, "dinov2", -1)
    with pytest.raises(ValueError):
        grid_to_pairs(d, bad)
