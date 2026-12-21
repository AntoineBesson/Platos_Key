"""CanViT-B canvas built from t glimpses of a frame, on the recipient grid (E2).

``GlimpseCanvas`` holds the recurrent state of a batch of scenes and adds glimpses one by one,
following a glimpse order (``pkw.active.orders``). The canvas grid is the recipient grid (14 x 14
from ``configs/recipient.yaml``) and the canvas is read with S1's ``CanViTEncoder.read_canvas``,
so a canvas after the first C2F or EG-C2F glimpse (the full scene) is exactly S1's CanViT donor
(E1's "t = 0"), and maps fitted on S1's CanViT cache apply unchanged.

Glimpse count convention: ``t`` is the number of glimpses taken. E1's CanViT donor is t = 1 here
(one full-scene glimpse); t = 0 is the canvas before any glimpse (the learned init, the same for
every frame).

``build_canvas_encoder`` wraps it as a ``pkw.types.Encoder`` for S5:

- ``incremental=False``: every ``encode`` call starts a fresh canvas and takes ``n_glimpses``
  glimpses; the order is re-seeded each call, so the same frames give the same tokens.
  With ``viewpoints="per_frame"`` (the default since the 17 Dec 2026 audit, BUG-02) each scene's
  C2F tile order and random viewpoints come from a generator seeded by its own pixels and the
  glimpse seed: a frame gets the same glimpses whatever batch or slot it is encoded in, and
  different frames get independent draws. ``"shared"`` is the S5 behaviour (one generator per
  batch, seeded each call), which gave every batch-1 frame the same viewpoints.
- ``incremental=True``: the canvas is kept across calls; each call adds ``n_glimpses`` glimpses
  of the frames it is given (the current MPC observation), continuing the order (C2F moves on to
  the next tiles and wraps to the full scene after its last level). ``reset()`` clears it between
  episodes. The batch size must stay the same between resets.

After each ``encode``, ``pixels_seen`` and ``coverage`` ([B] float) describe the frames of that
call (``pkw.active.coverage``); in incremental mode they reset whenever the frames change, since
glimpses of an earlier frame do not show the current one. ``glimpse_log`` records every glimpse
(t, frame index, box in frame pixels) for S6's GIFs.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import torch
from torch import Tensor

from pkw.active.coverage import Coverage, boxes_px
from pkw.active.orders import ORDERS, GlimpseOrder
from pkw.encoders.base import check_layers
from pkw.types import TokenGrid


@dataclass
class GlimpseRecord:
    t: int  # glimpse index since the last reset, from 0
    frame: int  # how many distinct frames were observed before this one
    boxes: Tensor  # [B, 4] (top, left, bottom, right) in frame pixels
    scales: Tensor  # [B]


@dataclass
class CanvasStep:
    """Canvas after ``t`` glimpses, with the frame coverage at that point."""

    t: int
    grid: TokenGrid
    pixels_seen: Tensor  # [B]
    coverage: Tensor  # [B]
    log: list[GlimpseRecord] = field(default_factory=list)


VIEWPOINTS = ("per_frame", "shared")


def frame_seeds(frames: Tensor, seed: int) -> list[int]:
    """One 63-bit seed per frame from its pixels and ``seed`` (batch- and slot-independent)."""
    x = frames.detach().cpu().contiguous()
    out = []
    for f in x:
        h = hashlib.blake2b(f.numpy().tobytes(), digest_size=8, key=str(int(seed)).encode())
        out.append(int.from_bytes(h.digest(), "little") & ((1 << 63) - 1))
    return out


class GlimpseCanvas:
    """Recurrent CanViT canvas for a batch of scenes, filled glimpse by glimpse.

    encoder: S1's ``CanViTEncoder`` (model, preprocessing, readout, grid).
    canvas_logits: segmentation probe on the canvas patch grid, needed for ``eg_c2f`` only.
    """

    def __init__(
        self,
        encoder,
        order: str,
        seed: int = 0,
        max_level: int = 2,
        canvas_logits=None,
        viewpoints: str = "per_frame",
    ):
        if order not in ORDERS:
            raise ValueError(f"unknown glimpse order {order!r}; choose from {ORDERS}")
        if viewpoints not in VIEWPOINTS:
            raise ValueError(f"viewpoints must be one of {VIEWPOINTS}")
        self.viewpoints = viewpoints
        self.encoder = encoder
        self.order_name = order
        self.seed = seed
        self.max_level = max_level
        self.canvas_logits = canvas_logits
        self.state = None
        self.order: GlimpseOrder | None = None
        self.coverage: Coverage | None = None
        self.log: list[GlimpseRecord] = []
        self.t = 0
        self.n_frames = 0
        self._frames: Tensor | None = None
        self._scene: Tensor | None = None

    # -- state ------------------------------------------------------------------------------
    @property
    def batch(self) -> int | None:
        return None if self.state is None else int(self.state.canvas.shape[0])

    def reset(self) -> None:
        self.state = self.order = self.coverage = self._frames = self._scene = None
        self.log, self.t, self.n_frames = [], 0, 0

    def _start(self, frames: Tensor) -> None:
        enc = self.encoder
        b = int(frames.shape[0])
        self.state = enc.init_state(b)
        seeds = frame_seeds(frames, self.seed) if self.viewpoints == "per_frame" else None
        self.order = GlimpseOrder(
            self.order_name,
            b,
            seed=self.seed,
            max_level=self.max_level,
            canvas_logits=self.canvas_logits,
            grid=enc.grid[0],
            sample_seeds=seeds,
        )

    def observe(self, frames: Tensor) -> None:
        """Set the frames the next glimpses look at ([B, 3, H, W] uint8)."""
        enc = self.encoder
        if self.state is None:
            self._start(frames)
        elif frames.shape[0] != self.batch:
            raise ValueError(f"batch changed from {self.batch} to {frames.shape[0]}; call reset()")
        if self._frames is not None and torch.equal(frames.cpu(), self._frames):
            return
        self._frames = frames.detach().cpu().clone()
        self._scene = enc.preprocess(frames).to(device=enc.device, dtype=enc.dtype)
        side = min(frames.shape[-2:])
        self.coverage = Coverage(frames.shape[0], side, enc.glimpse_px)
        self.n_frames += 1

    # -- glimpses ---------------------------------------------------------------------------
    def _canvas_grid(self) -> Tensor:
        return self.encoder.model.canvit.canvas_patch_grid(self.state.canvas).float()

    @torch.no_grad()
    def glimpse(self, n: int = 1) -> None:
        """Take ``n`` glimpses of the observed frames."""
        if self._scene is None:
            raise RuntimeError("call observe(frames) first")
        from canvit_pytorch import Viewpoint

        enc = self.encoder
        for _ in range(n):
            needs_canvas = self.order_name == "eg_c2f"
            centers, scales = self.order.next(self._canvas_grid() if needs_canvas else None)
            vp = Viewpoint(
                centers=centers.to(enc.device, torch.float32),
                scales=scales.to(enc.device, torch.float32),
            )
            self.state = enc.step(self._scene, self.state, vp).state
            self.coverage.add(centers, scales)
            self.log.append(
                GlimpseRecord(
                    t=self.t,
                    frame=self.n_frames - 1,
                    boxes=boxes_px(centers, scales, self.coverage.side),
                    scales=scales.clone(),
                )
            )
            self.t += 1

    def read(self) -> TokenGrid:
        """Canvas on the recipient grid as S1's CanViT donor reads it (``[B, G, G, D]``)."""
        if self.state is None:
            raise RuntimeError("no canvas yet: call observe(frames)")
        return self.encoder.read_canvas(self.state)

    def pixels_seen(self) -> Tensor:
        return self.coverage.pixels_seen()

    def frame_coverage(self) -> Tensor:
        return self.coverage.coverage()

    @torch.no_grad()
    def run(self, frames: Tensor, ts: list[int]) -> dict[int, CanvasStep]:
        """Fresh canvas; read it after each t in ``ts`` (one pass, canvases are prefixes)."""
        if not ts or min(ts) < 0:
            raise ValueError("ts must be non-negative glimpse counts")
        self.reset()
        self.observe(frames)
        out: dict[int, CanvasStep] = {}
        for t in sorted(set(ts)):
            self.glimpse(t - self.t)
            out[t] = CanvasStep(
                t, self.read(), self.pixels_seen(), self.frame_coverage(), list(self.log)
            )
        return out


class GlimpseEncoder:
    """``pkw.types.Encoder`` over a ``GlimpseCanvas`` (see module docstring)."""

    def __init__(self, canvas: GlimpseCanvas, n_glimpses: int, incremental: bool = False):
        if n_glimpses < 0:
            raise ValueError("n_glimpses must be >= 0")
        self.canvas = canvas
        self.n_glimpses = n_glimpses
        self.incremental = incremental
        enc = canvas.encoder
        # Same model_id as S1's CanViT donor: the canvas lives in the same space, so the maps in
        # results/maps/ fitted on the S1 CanViT cache are looked up under this id.
        self.model_id = enc.model_id
        self.dim = enc.dim
        self.grid = enc.grid
        mode = "inc" if incremental else "fresh"
        vp = "" if canvas.viewpoints == "shared" else ":pf"
        self.name = f"{enc.model_id}:{canvas.order_name}:t{n_glimpses}:{mode}:seed{canvas.seed}{vp}"
        self.pixels_seen: Tensor | None = None
        self.coverage: Tensor | None = None

    def reset(self) -> None:
        self.canvas.reset()
        self.pixels_seen = self.coverage = None

    @property
    def glimpse_log(self) -> list[GlimpseRecord]:
        return self.canvas.log

    @torch.no_grad()
    def encode(self, frames: Tensor, layers: list[int]) -> dict[int, TokenGrid]:
        check_layers(layers, 0)
        if not self.incremental:
            self.canvas.reset()
        self.canvas.observe(frames)
        self.canvas.glimpse(self.n_glimpses)
        self.pixels_seen = self.canvas.pixels_seen()
        self.coverage = self.canvas.frame_coverage()
        return {-1: self.canvas.read()}


def released_probe_repo() -> str:
    """The ADE20K probe released for CanViT-B (in21k) on a 32 x 32 canvas of 512 px scenes."""
    from canvit_pytorch.hub.repos import released_ade20k_probe

    return released_ade20k_probe("in21k", scene_size_px=512, canvas_grid_size=32)


def probe_logits(probe, device=None):
    """Wrap a ``SegmentationProbe`` as canvas grid [B, G, G, D] -> logits [B, C, G, G].

    The probe is a 1 x 1 convolution, so it runs on any canvas grid; on the 14 x 14 grid it sees
    coarser canvas cells than it was trained on, which only steers where EG-C2F looks.
    """
    probe = probe.eval()
    if device is not None:
        probe = probe.to(device)

    def fn(canvas_grid: Tensor) -> Tensor:
        p = next(probe.parameters())
        return probe(canvas_grid.to(device=p.device, dtype=p.dtype)).float()

    return fn


def build_canvas_encoder(
    order: str,
    n_glimpses: int,
    seed: int = 0,
    device: str | torch.device | None = None,
    incremental: bool = False,
    *,
    encoder=None,
    probe=None,
    probe_repo: str | None = None,
    max_level: int = 2,
    viewpoints: str = "per_frame",
    **encoder_kwargs,
) -> GlimpseEncoder:
    """CanViT-B glimpse encoder for E2 (S5's entry point).

    encoder: an existing ``CanViTEncoder`` (tests pass a tiny one); built from the released
        weights otherwise, with ``encoder_kwargs`` (readout, glimpse_px, scene_px, dtype).
    probe / probe_repo: segmentation probe for ``eg_c2f``; defaults to ``released_probe_repo()``.
    """
    if encoder is None:
        from pkw.encoders.canvit import CanViTEncoder

        encoder = CanViTEncoder(device=device, **encoder_kwargs)
    logits = None
    if order == "eg_c2f":
        if probe is None:
            from canvit_pytorch import SegmentationProbe

            probe = SegmentationProbe.from_pretrained(probe_repo or released_probe_repo())
        logits = probe_logits(probe, encoder.device)
    canvas = GlimpseCanvas(
        encoder,
        order,
        seed=seed,
        max_level=max_level,
        canvas_logits=logits,
        viewpoints=viewpoints,
    )
    return GlimpseEncoder(canvas, n_glimpses, incremental=incremental)
