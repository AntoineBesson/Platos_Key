"""Donors and maps for the controls added after the S6 review (paper section 4.7).

Everything here plugs into the E1 planning and rollout runners as an ordinary donor or map, so
the controls run through exactly the same code path as the main results.

Donors (``build_donor``):

- ``dinov2_b``: DINOv2-B/14 from torch.hub, read like the recipient (same preprocessing, 196 px,
  14 x 14 grid, 768 dims). Control (b), same-family positive control: a map from a sibling of the
  recipient should plan close to native if the pipeline does not penalize every map.
- ``dinov2_lr{N}``: the recipient itself (DINOv2-S/14) on frames downsampled to N px and resized
  back, with the identity map. Control (e): separates "glimpses" from "low resolution" for E2 at
  t = 1, where CanViT sees the whole frame through one 128 px glimpse.
- any S1 short name (``dinov3``, ...), and ``canvit_{order}_t{n}`` canvases (E2 per-t maps).

Maps:

- ``noise_iso+{donor}+{map}`` and ``noise_cov+{donor}+{map}`` (donor ``dinov2``, layer -1):
  control (a), noise calibration. Native tokens plus noise whose relative residual (the metric of
  ``pkw.metrics.relative_residual``) equals the val residual of the reference map
  ``{donor}_L{layer}_{map}``; ``iso`` is isotropic, ``cov`` is drawn from the reference map's own
  val residuals (their mean and covariance over the 384 dims, independent across tokens). A
  ``+L{layer}`` suffix picks a donor layer other than -1. The noise is a deterministic function
  of the input tokens (seeded by their bytes), so CEM's repeated encodes of a start frame see the
  same noise, as they would see the same map error.
"""

from __future__ import annotations

import re
import zlib

import torch
from torch import Tensor

LOWRES = re.compile(r"^dinov2_lr(\d+)$")
NOISE = re.compile(r"^noise_(iso|cov)\+([a-z0-9_]+)\+([a-z_]+)(?:\+L(-?\d+))?$")

# Extra donors' model ids (cache/ folder names).
EXTRA_MODEL_IDS = {"dinov2_b": "dinov2_vitb14"}


def model_id(donor: str) -> str:
    m = LOWRES.match(donor)
    if m:
        return f"dinov2_vits14_lr{m.group(1)}"
    return EXTRA_MODEL_IDS.get(donor, donor)


def is_native_view(donor: str) -> bool:
    """Donors that already live in the recipient space (identity map allowed)."""
    return donor == "dinov2" or bool(LOWRES.match(donor))


class LowResEncoder:
    """Wraps an encoder: frames are downsampled to ``side`` px (short side, antialiased) and
    resized back to their size before the inner encoder sees them."""

    def __init__(self, inner, side: int):
        self.inner, self.side = inner, int(side)
        self.model_id = f"{inner.model_id}_lr{self.side}"
        self.dim, self.grid = inner.dim, getattr(inner, "grid", None)
        self.depth = getattr(inner, "depth", None)

    @staticmethod
    def degrade(frames: Tensor, side: int) -> Tensor:
        import torch.nn.functional as F

        h, w = frames.shape[-2:]
        s = side / min(h, w)
        x = frames.float()
        lo = F.interpolate(
            x,
            size=(round(h * s), round(w * s)),
            mode="bilinear",
            antialias=True,
            align_corners=False,
        )
        up = F.interpolate(lo, size=(h, w), mode="bilinear", align_corners=False)
        return up.round().clamp(0, 255).to(torch.uint8)

    def encode(self, frames: Tensor, layers: list[int]):
        return self.inner.encode(self.degrade(frames, self.side), layers)


def build_donor(name: str, device=None, dtype=torch.float32, **kw):
    """Any donor name the runners accept (see module docstring)."""
    from pkw.encoders import build_encoder
    from pkw.run.common import parse_canvas_donor

    if name == "dinov2_b":
        from pkw.encoders.dinov2 import DINOv2Encoder

        return DINOv2Encoder(name="dinov2_vitb14", device=device, dtype=dtype, **kw)
    m = LOWRES.match(name)
    if m:
        return LowResEncoder(build_encoder("dinov2", device=device, dtype=dtype, **kw), m.group(1))
    from pkw.run.e2_closed import AccumulatedCanvasEncoder, parse_acc_donor

    acc = parse_acc_donor(name)
    if acc is not None:
        from pkw.active import build_canvas_encoder

        inner = build_canvas_encoder(
            acc[0], acc[1], seed=0, device=device, dtype=dtype, incremental=True
        )
        return AccumulatedCanvasEncoder(inner, acc[1])
    parsed = parse_canvas_donor(name)
    if parsed is not None:
        from pkw.active import build_canvas_encoder
        from pkw.run.common import canvas_viewpoints

        enc = build_canvas_encoder(
            parsed[0],
            parsed[1],
            seed=0,
            device=device,
            dtype=dtype,
            viewpoints=canvas_viewpoints(name),
        )
        enc.model_id = name  # the canvas shares CanViT's id; keep its cache apart
        return enc
    return build_encoder(name, device=device, dtype=dtype, **kw)


# -- noise calibration ---------------------------------------------------------------------


def parse_noise(map_name: str) -> dict | None:
    """{kind, donor, map, layer} for a noise map name, else None."""
    m = NOISE.match(map_name)
    if not m:
        return None
    return {
        "kind": m.group(1),
        "donor": m.group(2),
        "map": m.group(3),
        "layer": int(m.group(4)) if m.group(4) is not None else -1,
    }


def _seed_of(x: Tensor) -> int:
    return zlib.crc32(x.detach().to("cpu", torch.float32).contiguous().numpy().tobytes())


class NoiseMap:
    """``LatentMap`` on recipient tokens: x + mean + L z, z ~ N(0, I) seeded by x's bytes.

    ``L`` is ``sigma * I`` (iso) or a Cholesky factor of the residual covariance (cov). One
    seed per frame (leading dim), so a frame's noise does not depend on its batch.
    """

    name = "noise"

    def __init__(self, kind: str = "iso", ref: str = ""):
        self.kind, self.ref = kind, ref
        self.L: Tensor | None = None
        self.mean: Tensor | None = None
        self.diag: dict = {}

    def fit_residual(self, R: Tensor, Yc_sq: float, target_rel: float) -> NoiseMap:
        """R [n, d]: reference residuals Y - f(X) on val; Yc_sq = ||Y - mean(Y)||_F^2 / n;
        target_rel: the reference map's val relative residual. Scales the noise so that
        E||noise||^2 / ||Y_c||^2 = target_rel^2 (exactly the reference's for ``cov``)."""
        R = R.to(torch.float64)
        d = R.shape[1]
        want = (target_rel**2) * Yc_sq  # mean squared norm per token
        if self.kind == "iso":
            self.mean = torch.zeros(d, dtype=torch.float64)
            self.L = torch.eye(d, dtype=torch.float64) * (want / d) ** 0.5
        else:
            mu = R.mean(0)
            C = torch.cov(R.T)
            # Rescale (mean and spread together) so the expected norm matches exactly.
            have = float(mu.square().sum() + torch.diagonal(C).sum())
            s = (want / have) ** 0.5
            self.mean = mu * s
            self.L = torch.linalg.cholesky(C * s * s + 1e-10 * torch.eye(d, dtype=C.dtype))
        self.mean, self.L = self.mean.float(), self.L.float()
        self.diag = {"target_rel_residual": float(target_rel), "kind": self.kind}
        return self

    def fit(self, X: Tensor, Y: Tensor) -> NoiseMap:  # LatentMap contract; fitted by get_map
        return self

    def __call__(self, X: Tensor) -> Tensor:
        x = X.to(torch.float32)
        d = x.shape[-1]
        flat = x.reshape(x.shape[0], -1, d)
        out = torch.empty_like(flat)
        L, mu = self.L.to(x.device), self.mean.to(x.device)
        for b in range(flat.shape[0]):
            g = torch.Generator().manual_seed(_seed_of(flat[b]))
            z = torch.randn(flat.shape[1], d, generator=g).to(x.device)
            out[b] = flat[b] + mu + z @ L.T
        return out.reshape(x.shape)

    def state_dict(self) -> dict:
        return {
            "name": self.name,
            "config": {"kind": self.kind, "ref": self.ref},
            "L": self.L,
            "mean": self.mean,
            "diag": dict(self.diag),
        }

    def load_state_dict(self, sd: dict) -> NoiseMap:
        self.L, self.mean, self.diag = sd["L"], sd["mean"], dict(sd.get("diag", {}))
        return self


def load_any_map(state: dict):
    """``pkw.align.load_map`` plus the run-level maps defined here."""
    if state.get("name") == NoiseMap.name:
        return NoiseMap(**state["config"]).load_state_dict(state)
    if state.get("name") == "wm_linear":
        from pkw.run.wm_map import WMLinear

        return WMLinear().load_state_dict(state)
    from pkw.align import load_map

    return load_map(state)


@torch.no_grad()
def fit_noise_map(env: str, map_name: str, cache_root, maps_root) -> tuple[NoiseMap, dict]:
    """Fit a noise map from its reference map and the val caches (rule 4: val only)."""
    from pkw.run.maps import _apply, get_map, load_cached, load_split_pairs

    p = parse_noise(map_name)
    ref_map, ref_meta = get_map(
        env, p["donor"], p["layer"], p["map"], cache_root=cache_root, maps_root=maps_root
    )
    target = float(ref_meta["geometry"]["val_residual"])
    Yv, _ = load_cached("dinov2", -1, env, "val", cache_root)
    Yv = Yv.reshape(-1, Yv.shape[-1]).to(torch.float64)
    yc_sq = float((Yv - Yv.mean(0)).square().sum() / Yv.shape[0])
    R = None
    if p["kind"] == "cov":
        Xv, Yv2, _ = load_split_pairs(p["donor"], p["layer"], env, "val", cache_root)
        R = Yv2.to(torch.float64) - _apply(ref_map, Xv).to(torch.float64)
    else:
        R = torch.zeros(1, Yv.shape[1], dtype=torch.float64)
    m = NoiseMap(p["kind"], ref=f"{p['donor']}_L{p['layer']}_{p['map']}").fit_residual(
        R, yc_sq, target
    )
    return m, {"ref_geometry": ref_meta["geometry"], "ref": m.ref, "kind": p["kind"]}


def with_references(triples) -> list[tuple[str, int, str]]:
    """(donor, layer, map) triples with each noise map's reference triple placed before it, so
    prep caches and fits the reference first."""
    out: list[tuple[str, int, str]] = []
    for d, L, m in triples:
        p = parse_noise(m)
        ref = (p["donor"], p["layer"], p["map"]) if p else None
        if m == "wm_linear":  # trained through the world model from the ridge map
            ref = (d, L, "ridge")
        if ref and ref not in out:
            out.append(ref)
        if (d, L, m) not in out:
            out.append((d, L, m))
    return out


def cache_pairs(env: str, triples, maps_root=None) -> list[tuple[str, int]]:
    """(donor, layer) feature caches that fitting the missing maps among ``triples`` needs.

    A map already in results/maps/ needs no cache (the home quota on the cluster is tight, and
    caches of fitted maps were deleted). A missing noise map needs the recipient's val cache
    and, for ``cov``, its reference donor's cache."""
    from pkw.run.maps import map_path

    kw = {"root": maps_root} if maps_root is not None else {}
    need: set[tuple[str, int]] = set()
    for d, L, m in triples:
        if m in ("identity", "wm_linear") or "@" in m or map_path(env, d, L, m, **kw).exists():
            continue  # cross-domain maps (@ade20k) are fitted by pkw.run.xdomain
        p = parse_noise(m)
        if p:
            need.add(("dinov2", -1))
            if p["kind"] == "cov":
                need.add((p["donor"], p["layer"]))
        else:
            need.add((d, int(L)))
    return sorted(need)
