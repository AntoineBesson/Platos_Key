"""Gradient-trained maps: learned linear (affine) and a 2-layer MLP. MSE loss, Adam, seeded."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class _Trained:
    name = "trained"

    def __init__(self, epochs=20, lr=1e-3, batch_size=4096, weight_decay=0.0, seed=0, device=None):
        self.epochs, self.lr, self.batch_size = epochs, lr, batch_size
        self.weight_decay, self.seed, self.device = weight_decay, seed, device
        self.net: nn.Module | None = None
        self.mu_x = self.sd_x = self.mu_y = self.sd_y = None
        self.diag: dict = {}

    def _build(self, d_s: int, d_t: int) -> nn.Module:  # pragma: no cover - abstract
        raise NotImplementedError

    def _cfg(self) -> dict:
        return {
            "epochs": self.epochs,
            "lr": self.lr,
            "batch_size": self.batch_size,
            "weight_decay": self.weight_decay,
            "seed": self.seed,
        }

    def config(self) -> dict:
        return self._cfg()

    def fit(self, X: Tensor, Y: Tensor, val: tuple[Tensor, Tensor] | None = None) -> _Trained:
        """Standardises both sides with fit-split statistics, then minimises MSE.

        X and Y stay where they are (CPU is fine); minibatches move to `device`. If `val` is
        given as (X_val, Y_val), the val relative residual after each epoch is logged in
        diag["val_residual"] for choosing epochs, lr and width on val (rule 4).
        """
        g = torch.Generator().manual_seed(self.seed)
        dev = torch.device(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        n, d_s = X.shape
        d_t = Y.shape[1]
        self.mu_x, self.sd_x = _moments(X)
        self.mu_y, self.sd_y = _moments(Y)
        # Seeded init without touching the global RNG; fork the CUDA RNG too, since
        # manual_seed reseeds it (audit BUG-10).
        cuda_devs = [dev.index or 0] if dev.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devs):
            torch.manual_seed(self.seed)
            self.net = self._build(d_s, d_t).to(dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        steps = self.epochs * max(1, -(-n // self.batch_size))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        mx, sx, my, sy = (t.to(dev) for t in (self.mu_x, self.sd_x, self.mu_y, self.sd_y))
        losses, val_res = [], []
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=g)
            tot = 0.0
            for i in range(0, n, self.batch_size):
                idx = perm[i : i + self.batch_size]
                xb = (X[idx].to(dev, torch.float32) - mx) / sx
                yb = (Y[idx].to(dev, torch.float32) - my) / sy
                loss = ((self.net(xb) - yb) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(idx)
            losses.append(tot / n)
            if val is not None:
                self.net.eval()
                pred = torch.cat(  # chunked, so a large val set never sits on the GPU whole
                    [self(val[0][i : i + 65_536]).cpu() for i in range(0, len(val[0]), 65_536)]
                )
                val_res.append(_rel_residual(pred, val[1]))
                self.net.train()
        self.diag.update({"final_train_mse_std": losses[-1], "n_fit": n})
        if val is not None:
            self.diag["val_residual"] = val_res
        self.net.eval()
        return self

    @torch.no_grad()
    def __call__(self, X: Tensor) -> Tensor:
        if self.net is None:
            raise RuntimeError(f"{self.name} map is not fitted")
        p = next(self.net.parameters())
        mx, sx, my, sy = (t.to(p.device) for t in (self.mu_x, self.sd_x, self.mu_y, self.sd_y))
        x = (X.to(p.device, torch.float32) - mx) / sx
        return self.net(x) * sy + my

    def state_dict(self) -> dict:
        return {
            "name": self.name,
            "config": self.config(),
            "net": {k: v.detach().cpu() for k, v in self.net.state_dict().items()},
            "norm": {"mu_x": self.mu_x, "sd_x": self.sd_x, "mu_y": self.mu_y, "sd_y": self.sd_y},
            "diag": dict(self.diag),
        }

    def load_state_dict(self, sd: dict) -> _Trained:
        nm = sd["norm"]
        self.mu_x, self.sd_x, self.mu_y, self.sd_y = nm["mu_x"], nm["sd_x"], nm["mu_y"], nm["sd_y"]
        self.net = self._build(self.mu_x.shape[0], self.mu_y.shape[0])
        self.net.load_state_dict(sd["net"])
        self.net.eval()
        self.diag = dict(sd.get("diag", {}))
        return self


def _rel_residual(pred: Tensor, target: Tensor) -> float:
    p, t = pred.double().cpu(), target.double().cpu()
    return float((p - t).norm() / (t - t.mean(0)).norm())


def _moments(X: Tensor) -> tuple[Tensor, Tensor]:
    """Column mean and one global std: keeps relative feature scales, no blow-up of dead dims."""
    mu = torch.zeros(X.shape[1], dtype=torch.float64)
    sq = torch.zeros((), dtype=torch.float64)
    for i in range(0, X.shape[0], 65_536):
        c = X[i : i + 65_536].to(torch.float64)
        mu += c.sum(0).cpu()
        sq += (c * c).sum().cpu()
    n = X.shape[0]
    mu /= n
    var = sq / (n * X.shape[1]) - (mu * mu).mean()
    return mu.float(), var.clamp_min(1e-12).sqrt().float().expand(X.shape[1]).clone()


class LearnedLinear(_Trained):
    """Affine map trained by SGD. Same family as Ridge; tests whether optimisation matters."""

    name = "learned_linear"

    def _build(self, d_s, d_t):
        return nn.Linear(d_s, d_t)


class MLP(_Trained):
    """Linear -> GELU -> Linear."""

    name = "mlp"

    def __init__(self, hidden: int = 1024, **kw):
        super().__init__(**kw)
        self.hidden = hidden

    def config(self):
        return {"hidden": self.hidden, **self._cfg()}

    def _build(self, d_s, d_t):
        return nn.Sequential(nn.Linear(d_s, self.hidden), nn.GELU(), nn.Linear(self.hidden, d_t))
