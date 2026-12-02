"""Real-weight checks for S4. Skipped unless PKW_WEIGHTS=1 (needs Hugging Face; GPU optional).

    PKW_WEIGHTS=1 uv run --no-sync pytest -q -s tests/active/test_weights_active.py

Downloads CanViT-B (about 0.4 GB) and its released ADE20K canvas probe (a few MB).
"""

import os
import time

import pytest
import torch
from active_fixtures import frames

pytestmark = pytest.mark.skipif(
    os.environ.get("PKW_WEIGHTS") != "1", reason="set PKW_WEIGHTS=1 to run real-weight tests"
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def enc():
    pytest.importorskip("canvit_pytorch")
    from pkw.encoders.canvit import CanViTEncoder

    return CanViTEncoder(device=DEVICE)


@pytest.fixture(scope="module")
def probe():
    from canvit_pytorch import SegmentationProbe

    from pkw.active import released_probe_repo

    return SegmentationProbe.from_pretrained(released_probe_repo())


def test_first_glimpse_matches_s1(enc, probe):
    from pkw.active import build_canvas_encoder

    f = frames(b=4)
    ref = enc.encode(f, [-1])[-1].tokens
    for order in ("c2f", "eg_c2f"):
        got = build_canvas_encoder(order, 1, encoder=enc, probe=probe).encode(f, [-1])[-1].tokens
        assert torch.allclose(got, ref, atol=1e-5), order


@pytest.mark.parametrize("order", ["c2f", "eg_c2f", "random"])
def test_sixteen_glimpses(enc, probe, order):
    from pkw.active import GlimpseCanvas, probe_logits

    logits = probe_logits(probe, enc.device) if order == "eg_c2f" else None
    canvas = GlimpseCanvas(enc, order, seed=0, canvas_logits=logits)
    start = time.perf_counter()
    steps = canvas.run(frames(b=8), [1, 2, 4, 8, 16])
    secs = time.perf_counter() - start
    seen = [round(steps[t].pixels_seen.mean().item(), 3) for t in sorted(steps)]
    print(f"\n{order}: 8 frames x 16 glimpses on {DEVICE} in {secs:.1f} s; pixels_seen {seen}")
    for s in steps.values():
        assert s.grid.tokens.shape == (8, 14, 14, enc.dim) and torch.isfinite(s.grid.tokens).all()
    # Canvases move away from the t = 1 canvas as glimpses add detail.
    d = [(steps[t].grid.tokens - steps[1].grid.tokens).norm().item() for t in (2, 16)]
    assert d[1] > 0 and d[0] > 0
