"""DINO-WM behind the ``WorldModel`` contract, with a hook for any encoder after a ``LatentMap``.

The swap happens where DINO-WM encodes images: ``VWorldModel.encode_obs`` calls
``wm.encoder_transform`` (``Resize(196)``) and then ``wm.encoder``. ``swap_encoder`` replaces both:

- ``encoder_transform`` becomes the identity, so the swapped encoder sees the 224 px frame the
  planner built (DINO-WM's ``default_transform``: ``Resize(224)``, ``CenterCrop(224)``,
  ``Normalize(0.5, 0.5)``);
- ``encoder`` becomes a ``SwappedEncoder``: it undoes the normalization back to uint8 RGB, runs the
  donor ``Encoder`` (which does its own preprocessing), applies the ``LatentMap`` and returns
  ``[B, 196, 384]`` tokens, the tensor DINO-WM's predictor consumes.

Everything downstream (proprio and action concatenation, predictor, CEM, MPC, the env) is
DINO-WM's code, untouched. With the DINOv2 recipient as donor and the identity map, the latents
match the native ones (``tests/wm/``), so planning gives native numbers.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
from einops import rearrange
from torch import Tensor, nn

from pkw.types import Encoder, LatentMap, TokenGrid

RECIPIENT_GRID = (14, 14)
RECIPIENT_DIM = 384


class IdentityMap:
    """``LatentMap`` that returns its input: the native self-swap."""

    name = "identity"

    def fit(self, X: Tensor, Y: Tensor) -> IdentityMap:
        return self

    def __call__(self, X: Tensor) -> Tensor:
        return X

    def state_dict(self) -> dict:
        return {"name": self.name}


def to_uint8_frames(x: Tensor) -> Tensor:
    """Invert DINO-WM's ``Normalize(0.5, 0.5)``: [-1, 1] float -> uint8 RGB, same shape."""
    return ((x.float() * 0.5 + 0.5) * 255.0).round().clamp(0, 255).to(torch.uint8)


class SwappedEncoder(nn.Module):
    """Stands in for ``wm.encoder``: donor ``Encoder`` + ``LatentMap`` -> ``[B, H*W, d_t]``."""

    def __init__(
        self,
        donor: Encoder,
        latent_map: LatentMap,
        layer: int = -1,
        emb_dim: int = RECIPIENT_DIM,
        grid: tuple[int, int] = RECIPIENT_GRID,
        patch_size: int = 14,
    ):
        super().__init__()
        self.donor = donor
        self.latent_map = latent_map
        self.layer = layer
        self.emb_dim = emb_dim
        self.grid = grid
        self.patch_size = patch_size
        # VWorldModel only checks for "dino" in the name when it is built; kept for logs.
        self.name = f"swap:{donor.model_id}:L{layer}:{latent_map.name}"
        self.latent_ndim = 2

    def grids(self, x: Tensor) -> TokenGrid:
        """The donor TokenGrid after the map, for a normalized [B, 3, H, W] batch."""
        frames = to_uint8_frames(x)
        g = self.donor.encode(frames, [self.layer])[self.layer]
        if tuple(g.tokens.shape[1:3]) != tuple(self.grid):
            raise ValueError(f"donor grid {tuple(g.tokens.shape[1:3])} != recipient {self.grid}")
        mapped = self.latent_map(g.tokens.float())
        if mapped.shape[-1] != self.emb_dim:
            raise ValueError(f"map output dim {mapped.shape[-1]} != recipient {self.emb_dim}")
        return TokenGrid(tokens=mapped, cls=None, model_id=self.name, layer=self.layer)

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        tokens = self.grids(x).tokens
        return rearrange(tokens, "b h w d -> b (h w) d").to(x.device)


class DedupEncoder(nn.Module):
    """Wraps ``wm.encoder``: a batch of identical images is encoded once and expanded.

    DINO-WM's CEM repeats the start observation for each of its 300 samples and re-encodes the
    copies at every optimization step. Encoding one copy gives the same tokens (up to kernel
    batch-size effects) at 1/300 of the cost, which matters most for large donors in E1.
    Attributes the world model reads (``name``, ``emb_dim``, ``patch_size``) pass through.
    """

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner
        for k in ("name", "emb_dim", "patch_size", "latent_ndim"):
            if hasattr(inner, k):
                setattr(self, k, getattr(inner, k))

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[0] > 1 and bool((x == x[:1]).all()):
            z = self.inner(x[:1])
            return z.expand(x.shape[0], *z.shape[1:])
        return self.inner(x)


def _identity(x: Tensor) -> Tensor:
    return x


@contextmanager
def swap_encoder(wm: nn.Module, encoder: nn.Module):
    """Temporarily replace ``wm.encoder`` (and its 196 px resize) with ``encoder``.

    ``encoder_transform`` is a torchvision ``Compose`` (not a module) in DINO-WM, so it is
    replaced by a plain function.
    """
    old_enc, old_tf = wm.encoder, wm.encoder_transform
    wm.encoder, wm.encoder_transform = encoder, _identity
    try:
        yield wm
    finally:
        wm.encoder, wm.encoder_transform = old_enc, old_tf


class _FixedTokens(nn.Module):
    """An encoder that returns given tokens: lets ``VWorldModel.rollout`` start from latents."""

    def __init__(self, tokens: Tensor):
        super().__init__()
        self.tokens = tokens
        self.name = "fixed"

    def forward(self, x: Tensor) -> Tensor:
        return self.tokens


class DinoWM:
    """A loaded DINO-WM checkpoint as a ``WorldModel``.

    ``encode_native`` and ``rollout`` work on TokenGrids of the visual tokens; DINO-WM also
    conditions on proprio, which ``rollout`` takes as ``proprio0``. ``plan`` runs DINO-WM's own
    planner (CEM or MPC-CEM) in its env, optionally with a swapped encoder (``pkw.wm.plan``).
    """

    def __init__(self, wm: nn.Module, model_cfg, device: torch.device | str = "cuda"):
        wm.eval()  # VWorldModel.eval returns None
        self.wm = wm
        self.cfg = model_cfg
        self.device = torch.device(device)
        self.num_hist = int(model_cfg.num_hist)
        self.frameskip = int(model_cfg.frameskip)

    @classmethod
    def load(cls, ckpt_dir, device: str = "cuda") -> DinoWM:
        """``ckpt_dir`` is ``<ckpt_base>/outputs/<model_name>`` (holds hydra.yaml)."""
        from pathlib import Path

        from omegaconf import OmegaConf

        from pkw.wm.dinowm import setup

        setup()
        import plan as dplan

        ckpt_dir = Path(ckpt_dir)
        model_cfg = OmegaConf.load(ckpt_dir / "hydra.yaml")
        wm = dplan.load_model(
            ckpt_dir / "checkpoints" / "model_latest.pth",
            model_cfg,
            model_cfg.num_action_repeat,
            device=torch.device(device),
        )
        return cls(wm, model_cfg, device)

    # -- WorldModel contract ---------------------------------------------------------------
    @torch.no_grad()
    def encode_native(self, frames: Tensor) -> TokenGrid:
        """frames: [B, 3, H, W] uint8 RGB -> native DINOv2 visual tokens on the 14 x 14 grid."""
        from torchvision import transforms

        x = frames.to(self.device).float() / 255.0
        x = transforms.Compose(
            [
                transforms.Resize(224),
                transforms.CenterCrop(224),
                transforms.Normalize([0.5] * 3, [0.5] * 3),
            ]
        )(x)
        z = self.wm.encoder(self.wm.encoder_transform(x))  # [B, 196, 384]
        h, w = RECIPIENT_GRID
        return TokenGrid(
            tokens=rearrange(z, "b (h w) d -> b h w d", h=h, w=w).float(),
            cls=None,
            model_id=self.wm.encoder.name,
            layer=-1,
        )

    @torch.no_grad()
    def rollout(
        self, z0: TokenGrid, actions: Tensor, proprio0: Tensor | None = None
    ) -> list[TokenGrid]:
        """Open-loop prediction with ``VWorldModel.rollout``, starting from visual tokens ``z0``.

        z0: [B, 14, 14, 384], one start frame (already mapped, for a swap).
        actions: [B, T + 1, A] normalized world-model actions, A = frameskip * env action dim;
            as in DINO-WM, the first one is attached to the start frame.
        proprio0: [B, P] normalized proprio of the start frame (DINO-WM conditions on it).
        Returns T + 2 TokenGrids: the start, then each predicted step (visual tokens only).
        """
        if proprio0 is None:
            raise ValueError("DINO-WM conditions on proprio: pass proprio0 [B, P]")
        b = z0.tokens.shape[0]
        fixed = _FixedTokens(rearrange(z0.tokens.to(self.device).float(), "b h w d -> b (h w) d"))
        obs0 = {
            "visual": torch.zeros(b, 1, 3, 1, 1, device=self.device),
            "proprio": proprio0.to(self.device).float().unsqueeze(1),
        }
        with swap_encoder(self.wm, fixed):
            z_obses, _ = self.wm.rollout(obs0, actions.to(self.device).float())
        h, w = RECIPIENT_GRID
        vis = rearrange(z_obses["visual"], "b t (h w) d -> b t h w d", h=h, w=w).float()
        return [
            TokenGrid(tokens=vis[:, t], cls=None, model_id=z0.model_id, layer=z0.layer)
            for t in range(vis.shape[1])
        ]

    def plan(self, z0: TokenGrid | None, z_goal: TokenGrid | None, cfg: dict) -> dict:
        """Closed-loop planning through DINO-WM's own ``planning_main``, encoder optionally swapped.

        DINO-WM samples start and goal states from its seed and renders them in the env, so
        ``z0`` and ``z_goal`` are not used. ``cfg`` keys: ``config_name`` (e.g. ``plan_pusht``),
        ``overrides`` (Hydra overrides, with ``model_name`` and ``ckpt_base_path``), ``out_dir``,
        ``encoder`` (a ``SwappedEncoder``, or None for native). The checkpoint is reloaded by
        DINO-WM's code; ``self.wm`` is not used.
        """
        from pkw.wm.dinowm import run_plan

        return run_plan(
            cfg["config_name"],
            list(cfg.get("overrides", [])),
            cfg["out_dir"],
            encoder=cfg.get("encoder"),
        )
