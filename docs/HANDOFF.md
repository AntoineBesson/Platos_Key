# Plato's Key for World Models: Research Handoff

Nov 30, 2026 · @Antoine Besson

## Mission and research questions

We test whether world embeddings are interchangeable across vision models in the functional sense of Plato's Key. A closed-form rotation plus scale should move one model's scene representation into another model's world model, and that world model should still predict and plan correctly. We then extend the test to active vision: a canvas built from a few glimpses should stand in for a full-view embedding.

| ID | Question | Main measure |
| --- | --- | --- |
| RQ1 | Encoder swap: can DINO-WM, trained on DINOv2 features, plan with rotated features from DINOv3, SigLIP 2, V-JEPA 2 or CanViT? | Planning success retained vs native DINOv2 |
| RQ2 | Geometry vs function: do retrieval, mKNN and CKA predict functional retention, or does the Plato's Key gap reappear? | Rank correlation between geometric scores and retention |
| RQ3 | Dynamics: does a map that works for one-step prediction survive multi-step rollouts? | Prediction error vs horizon, swapped vs native |
| RQ4 | Glimpse-to-plan: how many CanViT glimpses before the rotated canvas plans as well as a full view? | Success vs number of glimpses and vs pixels seen |
| RQ5 | Stretch, world understanding: does V-JEPA 2's surprise still separate possible from impossible physics on rotated donor features? | Possible-vs-impossible accuracy retained |

Deliverables: a public repo, two blog posts (weeks 3 and 8), demo GIFs of plans made from glimpses, and a short arXiv note.

## State of play (30 Nov 2026)

The functional swap test exists only for LLMs, and the image-model claims circulating this week are geometric. A partial search found no world-model or active-vision version yet; run a fresh literature check in week 1.

| Work | Date | What it shows | What it does not show |
| --- | --- | --- | --- |
| X post: Krea 2 12B to Qwen3.5 vision (shared by Antoine, unverified, no link) | \~30 Nov 2026 | Krea layer 10 to Qwen vision layer 6, one rotation + scale, 200 images: held-out retrieval of the exact image 68% of the time | Retrieval is geometry, not function. Gallery size, pooling and controls unknown. Krea vs its own realism adapter is near-identical by construction |
| [Plato's Key, Hazy Research](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) | 25 Nov 2026 | Rotation + scale moves a subject key between LLMs: median 41% transfer, about 73% of self-swap, 20 pairs. Layers picked by mKNN give 4.5% | Base LLMs and single-hop facts only. No code released |
| [CanViT](https://arxiv.org/abs/2603.22570) (Berreby et al., NeurIPS 2026) | Mar 2026 | Glimpse-based ViT with a scene canvas, distilled from DINOv3; generalizes across canvas size | Never used with a world model |
| [SAPS](https://arxiv.org/abs/2503.01881) and [R3L](https://arxiv.org/abs/2404.12917) (Ricciardi et al.) | 2024 to 2025 | Zero-shot stitching of encoders into controllers in visual RL (CarRacing, LunarLander) | Small per-task CNNs; no foundation models, no world-model planning |
| [V-JEPA 2](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/) and [IntPhys 2](https://arxiv.org/abs/2506.09849) (Meta) | Jun 2025 | Open video world model weights and code; new intuitive-physics benchmark | On IntPhys 2, evaluated models sit near chance, so it cannot measure transfer |
| [DINO-WM](https://arxiv.org/abs/2411.04983) (Zhou et al., ICML 2025) | Nov 2024 | Predicts future DINOv2 patch features, plans with MPC. [Repo](https://github.com/gaoyuezhou/dino_wm) ships datasets and checkpoints for PointMaze, PushT, Wall | Encoder fixed to DINOv2 |
| [Latent Space Translation](https://arxiv.org/abs/2311.00664) (Maiorca et al., NeurIPS 2023) | Nov 2023 | Closed-form maps stitch encoders to decoders without training (ResNet, CNN, ViT; classification, reconstruction) | No dynamics, no planning |

How to read the X post rigorously:

- 68% top-1 only means something next to the gallery size: 68% of 40 candidates and 68% of 10,000 are different results.
- If each image was pooled to one vector, 200 samples in thousands of dimensions leaves the rotation heavily underdetermined. Held-out testing helps, but it still needs a random-rotation control and a shuffled-pairs control.
- A model and its own adapter share most weights, so near-perfect alignment there is expected and is not evidence of convergence.

What it means for us: others are already moving on image models within days of the post. Our edge is functional tests (planning success, rollouts) and active vision. We still report retrieval, as the geometry baseline.

## Hypotheses, success criteria and decision rules

The thresholds below are proposals to freeze at the end of week 1, after E0 gives real baselines. Every outcome is publishable; the table says what we claim in each case.

| ID | Hypothesis | Test | Pass if | If it fails |
| --- | --- | --- | --- | --- |
| H1 | Rotation + scale is enough to plan with a foreign encoder | E1 | At least one donor keeps 70% or more of native success on 2 of 3 tasks | Compare ridge and learned linear maps. If they pass, claim "shared up to a linear map, not a rotation" |
| H2 | Geometric similarity predicts function poorly | E1 layer sweep | Spearman correlation between retrieval or mKNN and planning retention below 0.5 | A strong correlation is also a result: geometry is a usable proxy for vision world models |
| H3 | Swap errors compound over rollouts | E1 rollouts | Swapped prediction error grows faster with horizon than native | Flat curves mean the predictor corrects the shift: report as robustness |
| H4 | A glimpse canvas can replace a full view for planning | E2 | Rotated canvas reaches 90% of native success while seeing under 50% of the pixels | Report the success vs glimpses curve and where it saturates |
| H5 | Physics knowledge transfers through the rotation | E3 | Possible-vs-impossible accuracy keeps 80% of its margin above chance | Drop E3 from the paper, keep a short negative note |

Kill and pivot rules:

- E0 cannot match the DINO-WM paper's success rates within 10 points by end of week 1: retrain a small DINO-WM on PushT ourselves and use that as recipient.
- E1 retention under 20% for every donor and every map, learned maps included: pivot the write-up to why world-model predictors are encoder-specific, with the geometry-vs-function analysis as the core.
- A clearly overlapping paper appears: keep the repo, narrow to E2 (active vision), which is the hardest part to duplicate.

## Method spec

The recipient side is fixed: the exact tensor DINO-WM's predictor consumes (DINOv2 patch tokens). We sweep donor encoders, donor layers and map types, and fit every map in closed form on paired frames.

### Alignment map (Plato's Key rotation + scale)

Pairs are the same frame through both encoders, same patch position after grid alignment. Each patch token is one sample, so n = frames × tokens. X is n × d\_s (donor), Y is n × d\_t (recipient), μ are column means, tildes are centered.

```latex
\tilde X^\top \tilde Y = U \Sigma V^\top \quad (\text{thin SVD}), \qquad R = U V^\top \in \mathbb{R}^{d_s \times d_t}
```

```latex
s = \frac{\lVert \tilde Y \rVert_F}{\lVert \tilde X \rVert_F}, \qquad f(x) = s\,(x - \mu_X)\,R + \mu_Y
```

- When d\_s differs from d\_t, R is semi-orthogonal and the map has rank min(d\_s, d\_t). Also run a PCA-k variant: project both sides to their top k components (k in 64, 128, 256) before fitting.
- One global map per (donor model, donor layer). CLS and register tokens are excluded from the fit and dropped, unless the recipient consumes them.
- The scale follows the Hazy post (ratio of centered norms). Log the least-squares scale too, for comparison only.

### Token grids and preprocessing

- Choose the donor input resolution so its patch grid equals the recipient grid (DINOv2 uses 14 px patches, DINOv3 and SigLIP 2 use 16 px). If no resolution matches, bilinearly resize the donor token map to the recipient grid and log it.
- Read DINO-WM's DINOv2 variant, feature size and grid from its checkpoint config in E0; the README does not state them.
- Each encoder applies its own preprocessing; the swap happens after encoding, never on pixels.

### Splits

| Split | Content | Used for |
| --- | --- | --- |
| fit | Up to 5,000 frames from DINO-WM training trajectories | Fitting maps |
| val | Separate training trajectories | Donor layer choice, PCA k, ridge alpha |
| test | Planning episodes and held-out trajectories | All reported numbers, touched once per config |

### Metrics

- Planning success rate per task, and retention = swapped success / native success.
- Open-loop prediction from a swapped start: cosine similarity and MSE to the native encoding of the true future frame, for horizons k = 1 to H.
- Geometry: held-out retrieval top-1 with the gallery size stated, mKNN (k = 10), linear CKA.
- Map fit: relative residual on held-out pairs.

### Baselines and controls

| Kind | What | Role |
| --- | --- | --- |
| Ceiling | Native DINOv2 into DINO-WM | Self-swap reference |
| Floor | Random orthogonal map with the same scale | Chance-level structure |
| Floor | Procrustes fit on shuffled pairs | Tests whether any fit looks good |
| Alternative map | Ridge (affine), learned linear, 2-layer MLP | Is rotation the bottleneck? |
| Upper bound | DINO-WM predictor retrained on donor features (1 task, 1 donor) | Best achievable with that encoder |

Statistics: 3 planning seeds minimum, 95% bootstrap intervals over episodes, every number with its episode count.

## Experiments

Four experiments run in order: E0 is the gate, E1 is the core result, E2 is the headline, E3 is optional.

&#91;embedded content: E1 and E2 pipeline · three encoder paths into one frozen world model\]

The native path is the ceiling; E1 and E2 differ only in what feeds the rotation.

### E0. Reproduce DINO-WM (week 1)

1. Download the released datasets and checkpoints for PointMaze, PushT and Wall.
2. Run CEM planning as in the README and compare success rates with the paper.
3. Read the DINOv2 variant, feature size, input resolution and patch grid from the checkpoint config.
4. Time one planning episode on the RTX 2060 and on a rented GPU.

Output: `results/e0/`, an EXPERIMENTS.md entry, and the frozen recipient spec in `configs/recipient.yaml`.

### E1. Encoder swap into the world model (weeks 2 to 3, ablations in week 7)

- Donors: DINOv3 ViT-B/16, SigLIP 2 B/16, V-JEPA 2 (per-frame, see note), CanViT-B after its first full-scene glimpse (t = 0).
- Maps: rotation + scale, PCA-k rotation, ridge, learned linear, MLP, plus the two floor controls.
- Donor layers: final layer first, then every second layer from the middle of the network.
- Runs: (1) open-loop rollouts on held-out trajectories, horizons 1 to H; (2) closed-loop CEM planning on test episodes.
- Outputs: retention table (donor × map × task), error-vs-horizon curves, and a scatter of geometric score vs planning retention.
- V-JEPA 2 note: it encodes 2-frame tubelets. Feed each frame duplicated as a static clip; log the choice.

### E2. Glimpse-to-plan (weeks 4 to 5)

- Build CanViT-B's canvas from t glimpses, t in 1, 2, 4, 8, 16, with three glimpse orders: coarse-to-fine (C2F), entropy-guided C2F (EG-C2F), random.
- Set the canvas grid to match the recipient grid. Upsample env frames if glimpses at the smallest scale cover too few pixels.
- Rotate the canvas into DINOv2 space and plan with DINO-WM.
- Closed-loop variant: at each MPC replanning step, add new glimpses of the current frame to the canvas instead of restarting it.
- Outputs: success vs t and success vs fraction of pixels seen, per glimpse order, plus GIFs of plans made from glimpses.

### E3. Intuitive physics (stretch, week 6)

- Rotate donor features into V-JEPA 2's encoder output space and score surprise with V-JEPA 2's predictor.
- Use the original IntPhys possible vs impossible pairs; skip IntPhys 2, where models sit near chance.
- Output: pairwise accuracy retained vs native V-JEPA 2.

## Repo structure and interface contracts

One Python package, `pkw`, with a module per workstream so parallel sessions never edit the same files. `src/pkw/types.py` is the contract between sessions and is frozen after S0.

```text
platos-key-world/
  README.md                 # what, why, how to reproduce
  CLAUDE.md                 # rules for every Claude Code session (Appendix)
  pyproject.toml            # uv, Python 3.11
  configs/                  # recipient.yaml, donors/*.yaml, maps/*.yaml, exp/*.yaml
  src/pkw/
    types.py                # TokenGrid, Encoder, LatentMap, WorldModel (frozen)
    encoders/               # dinov2, dinov3, siglip2, vjepa2, canvit wrappers   (S1)
    align/                  # procrustes, ridge, linear, mlp, controls            (S2)
    metrics/                # retrieval, mknn, cka, rollout errors                (S2)
    wm/                     # DINO-WM adapter: encode, rollout, plan              (S3)
    active/                 # CanViT canvas builder, glimpse orders               (S4)
    run/                    # experiment runners for E0 to E3                     (S5)
  scripts/                  # cache_features.py, fit_maps.py, eval_rollout.py, eval_plan.py
  third_party/dino_wm/      # git submodule, pinned commit
  tests/                    # unit tests per module
  cache/                    # feature cache (gitignored)
  results/                  # run outputs (gitignored, summaries committed in reports/)
  reports/                  # figures and tables for posts
  docs/
    HANDOFF.md              # export of this doc
    STATUS.md               # per-session status: done, blocked, next
    EXPERIMENTS.md          # append-only run log
    DECISIONS.md            # dated decisions and why
    blog/                   # post drafts
```

Contract in `src/pkw/types.py`:

```python
from dataclasses import dataclass
from typing import Protocol
from torch import Tensor

@dataclass
class TokenGrid:
    tokens: Tensor            # [B, H, W, D], float32 in memory, fp16 in cache
    cls: Tensor | None        # [B, D] or None
    model_id: str             # e.g. "dinov3_vitb16"
    layer: int                # -1 = final layer

class Encoder(Protocol):
    model_id: str
    dim: int
    def encode(self, frames: Tensor, layers: list[int]) -> dict[int, TokenGrid]: ...
    # frames: [B, 3, H, W] uint8 RGB; the encoder does its own preprocessing

class LatentMap(Protocol):
    name: str
    def fit(self, X: Tensor, Y: Tensor) -> "LatentMap": ...   # X [n, d_s], Y [n, d_t]
    def __call__(self, X: Tensor) -> Tensor: ...             # [..., d_s] -> [..., d_t]
    def state_dict(self) -> dict: ...

class WorldModel(Protocol):
    def encode_native(self, frames: Tensor) -> TokenGrid: ...
    def rollout(self, z0: TokenGrid, actions: Tensor) -> list[TokenGrid]: ...
    def plan(self, z0: TokenGrid, z_goal: TokenGrid, cfg: dict) -> dict: ...
```

Conventions:

- Feature cache: `cache/{model_id}/layer{L}/{env}/{split}.safetensors`, fp16, with a frame-id index.
- Every run writes `results/{exp}/{run_id}/` containing `config.yaml`, `metrics.json`, the git SHA and the seed.
- Map checkpoints: `results/maps/{donor}_{layer}_{map}.pt`, so E1 and E2 reuse the same fits.

## Claude Code sessions

Seven sessions, at most three running at once, each in its own git worktree and owning its own directories. You are the integrator: sessions open PRs, you merge.

&#91;embedded content: Session dependencies · 7 sessions, 3 in parallel\]

Start S0 alone; once it merges, open S1, S2 and S3 in parallel. S4 waits for S1, and E1 runs wait for all three.

| Session | Owns | Branch | Starts after | Done when |
| --- | --- | --- | --- | --- |
| S0 Bootstrap | Scaffold, uv env, CLAUDE.md, `types.py`, CI, docs/ files | `main` | Nothing | `uv run pytest` passes in CI; `types.py` merged |
| S1 Encoders | `src/pkw/encoders/`, `scripts/cache_features.py` | `feat/encoders` | S0 | 5 wrappers return TokenGrid on the recipient grid; fit-split cache built for PushT |
| S2 Alignment | `src/pkw/align/`, `src/pkw/metrics/` | `feat/align` | S0 | A synthetic test recovers a known rotation and scale (error under 1e-4); all maps and controls tested |
| S3 World model | `src/pkw/wm/`, `third_party/dino_wm/` | `feat/wm` | S0 | E0 reproduced; planning with an identity map gives native numbers |
| S4 Active vision | `src/pkw/active/` | `feat/active` | S1 merged | Canvas after t glimpses returns a TokenGrid on the recipient grid, for 3 glimpse orders |
| S5 Runs | `src/pkw/run/`, `scripts/`, `configs/exp/` | `feat/runs` | S1, S2, S3 merged (E1); S4 merged (E2) | One command per experiment regenerates its tables and plots |
| S6 Report | `reports/`, `docs/blog/` | `feat/report` | First E1 results | Figures, GIFs and blog drafts build from `results/` |

Coordination rules:

1. One session per worktree: `git worktree add ../pkw-s1 -b feat/encoders`.
2. `src/pkw/types.py` changes only through a PR you approve. A session that needs a change stops and writes the request in `docs/STATUS.md`.
3. A session edits only the directories it owns. Cross-module needs go in `docs/STATUS.md` as a note to the owner.
4. Every session ends by updating its block in `docs/STATUS.md` (done, blocked, next) and logging any run in `docs/EXPERIMENTS.md`.
5. No number goes into a report without its config, git SHA, seed and episode count.
6. A job expected to run over 1 hour, or to download over 20 GB, needs your OK first.
7. Daily: read `docs/STATUS.md`, merge green PRs, restart blocked sessions with the note that unblocks them.

## 8-week plan

Weeks run Monday to Sunday from 30 Nov 2026, at about 10 hours a week of your time; Claude Code sessions do the bulk of the coding. Blog post 1 ships at the end of week 3, post 2 and the arXiv note at the end of week 8.

**Week 1 (30 Nov to 6 Dec): setup and E0**

- [ ] Literature check for 2025 to 2026 encoder swaps in world models and active vision (half a day)
- [ ] S0 bootstrap merged: repo, `types.py`, CLAUDE.md, CI
- [ ] S3 reproduces DINO-WM on PushT, then PointMaze and Wall
- [ ] Recipient spec frozen in `configs/recipient.yaml`
- [ ] Message Yohaï about E2 (uses CanViT)
- [ ] Freeze H1 to H5 thresholds in `docs/DECISIONS.md`

**Week 2 (7 to 13 Dec): E1 harness**

- [ ] S1: DINOv3 and SigLIP 2 wrappers, fit-split cache for PushT
- [ ] S2: Procrustes + scale with controls, synthetic recovery test
- [ ] First rotated-feature rollouts on PushT, final donor layer

**Week 3 (14 to 20 Dec): first results, go public**

- [ ] E1 planning on 3 tasks, 2 donors, rotation vs ridge vs floors
- [ ] Geometry vs function scatter, first version
- [ ] Repo public, blog post 1, X thread
- [ ] Email the Hazy Research authors with the repo

**Week 4 (21 to 27 Dec): E2 build**

- [ ] S4: CanViT canvas builder on the recipient grid, 3 glimpse orders
- [ ] V-JEPA 2 and CanViT t = 0 added as E1 donors

**Week 5 (28 Dec to 3 Jan): E2 runs**

- [ ] Success vs glimpses, open-loop and closed-loop
- [ ] First GIFs of plans made from glimpses

**Week 6 (4 to 10 Jan): E3 or buffer**

- [ ] Decide E3 in or out based on weeks 1 to 5
- [ ] If in: IntPhys possible vs impossible with rotated donors

**Week 7 (11 to 17 Jan): ablations**

- [ ] PCA-k, donor layer sweep, map types, rotation chaining through a third model
- [ ] Upper bound: predictor retrained on one donor, one task

**Week 8 (18 to 24 Jan): write and ship**

- [ ] Blog post 2 with GIFs, X thread
- [ ] Short arXiv note
- [ ] Retro: what goes into the next sprint

## Compute, storage and budget

Everything except the planning sweeps runs on the RTX 2060: E1 and E2 are inference plus closed-form fits. Rent a 24 to 48 GB GPU only for planning sweeps and the retrained-predictor upper bound.

| Resource | Used for | Notes |
| --- | --- | --- |
| RTX 2060, 6 GB | Wrappers, caching, map fits, tests, small rollouts | fp16 inference, batch size set per encoder |
| Rented GPU, 24 to 48 GB | CEM planning sweeps, E1 ablations, upper bound | Time one episode in E0 before sizing the sweep |
| Disk, about 50 GB free | Feature cache for the fit split | Estimate below |

Cache size per frame and layer, fp16, 16 × 16 grid: 0.2 MB at 384 dimensions, 0.39 MB at 768, 0.52 MB at 1024. Caching 5,000 fit frames for 4 donors at 4 layers each is about 80,000 grids, roughly 30 to 42 GB. Encode planning-time frames on the fly instead of caching them.

Budget rule: you set a monthly GPU cap in `docs/DECISIONS.md`; every session logs GPU hours in `docs/STATUS.md`.

## Risks, open decisions and publication

The biggest risk is speed, since image-model versions of Plato's Key are already appearing; going public at week 3 with a functional result is the mitigation.

| Risk | Mitigation |
| --- | --- |
| Someone publishes an image or world-model swap first | Public repo and post 1 by week 3; our core is functional (planning, rollouts) and active vision, which is hard to duplicate fast |
| DINO-WM does not reproduce, or planning is too slow | Start with PushT; rent a GPU early; fall back to retraining a small DINO-WM |
| Grid or dimension mismatch creates artifacts | Match resolutions first; report PCA-k and resized-grid variants side by side |
| V-JEPA 2 tubelets do not fit single frames | Static duplicated clips, logged as a choice; drop V-JEPA 2 from E1 if it breaks the harness |
| Overlap with M2B3 work on CanViT | Tell Yohaï in week 1; frame E2 as a pre-internship side study and offer to share results |
| Model licenses restrict release | Check DINOv3, SigLIP 2, V-JEPA 2 and CanViT terms before the repo goes public |
| BDL workload eats the hours | Fixed 10 hours a week; cut E3 first, then the upper bound |

Decisions you own:

- [ ] Repo name, and public from day 1 or from week 3
- [ ] GPU provider and monthly cap
- [ ] Blog platform and X account strategy
- [ ] E3 in or out (decide in week 6)
- [ ] Whether to share early results with the Hazy authors before or after post 1

Publication plan:

| When | Artifact | Content |
| --- | --- | --- |
| End of week 3 | Blog post 1, X thread, public repo | Can you swap the eyes of a world model? First E1 retention table, geometry vs function scatter |
| End of week 8 | Blog post 2, GIFs, X thread | Planning from glimpses: E2 curves and demos, E1 ablations |
| End of week 8 | arXiv note, 4 to 6 pages | E1 + E2 with controls; emails to the Hazy and DINO-WM authors |

## Appendix: CLAUDE.md and kickoff prompts

Export this doc to Markdown as `docs/HANDOFF.md`, commit the CLAUDE.md below at the repo root, then paste one kickoff prompt per session.

### CLAUDE.md

```markdown
# platos-key-world

Question: does a closed-form rotation + scale make world embeddings interchangeable across vision models, so a world model trained on one encoder can predict and plan with another? Full spec: docs/HANDOFF.md.

## Setup
- Python 3.11 with uv: `uv sync`, then `uv run pytest -q`.
- DINO-WM is in third_party/dino_wm (git submodule, pinned commit).

## Rules
1. At session start, read docs/HANDOFF.md and docs/STATUS.md.
2. Edit only the directories your session owns (HANDOFF, Claude Code sessions table).
3. Never edit src/pkw/types.py. Write change requests in docs/STATUS.md.
4. Fit maps on the fit split only. Choose layers and hyperparameters on val. Run test once per config.
5. Every run writes results/{exp}/{run_id}/ with config.yaml, metrics.json, git SHA and seed, and gets a line in docs/EXPERIMENTS.md.
6. Ask before any job over 1 hour or any download over 20 GB.
7. Math code is test-first: every map has a synthetic test with a known answer.
8. End of session: update your block in docs/STATUS.md (done, blocked, next), push, open a PR with test output.
9. Docs and posts: plain and specific, no em dashes, every number with its episode count and interval.

## Glossary
- donor: encoder whose features we map. recipient: the space the world model consumes (DINOv2 for DINO-WM).
- native: the recipient encoder in its own world model (ceiling).
- retention: swapped metric divided by native metric.
- glimpse order: C2F, EG-C2F or random (CanViT).
```

### S0 Bootstrap

```text
You are session S0 (Bootstrap) for the platos-key-world repo. Read docs/HANDOFF.md. Create the skeleton exactly as in "Repo structure and interface contracts": pyproject.toml with uv (torch, numpy, safetensors, pyyaml, pytest, ruff), src/pkw/ with empty modules, src/pkw/types.py as specified, CLAUDE.md from the Appendix, docs/STATUS.md with one block per session S0 to S6, docs/EXPERIMENTS.md and docs/DECISIONS.md with headers, a .gitignore covering cache/ and results/, a GitHub Actions workflow running ruff and pytest on CPU, and third_party/dino_wm as a pinned git submodule. Done when CI is green and types.py is merged. Do not implement encoders, maps or world-model code.
```

### S1 Encoders

```text
You are session S1 (Encoders) in worktree ../pkw-s1 on branch feat/encoders. Read CLAUDE.md and docs/HANDOFF.md (Method spec, Experiments). Implement Encoder wrappers in src/pkw/encoders/ for: DINOv2 (the recipient variant in configs/recipient.yaml), DINOv3 ViT-B/16, SigLIP 2 B/16, V-JEPA 2 (each frame duplicated into a static 2-frame clip) and CanViT-B (one full-scene glimpse, canvas as output). Each returns dict[layer, TokenGrid] on the recipient patch grid: choose the input resolution to match, otherwise bilinear-resize the token map and log a warning. If configs/recipient.yaml is missing, read the DINO-WM config yourself and post your reading in docs/STATUS.md. Write scripts/cache_features.py to cache the PushT fit split as fp16 safetensors under cache/. Tests: shapes, dtype, grid match, determinism, and the DINOv2 wrapper matching DINO-WM's own encoding within 1e-3.
```

### S2 Alignment

```text
You are session S2 (Alignment) in worktree ../pkw-s2 on branch feat/align. Read CLAUDE.md and docs/HANDOFF.md (Method spec). In src/pkw/align/ implement LatentMap classes: ProcrustesScale (centered, thin SVD, scale = ratio of centered Frobenius norms, handles d_s != d_t), PCAProcrustes(k), Ridge (alpha chosen on val), LearnedLinear, MLP (2 layers), RandomOrthogonal (same scale) and ShuffledProcrustes. Accumulate X^T Y in chunks: n can exceed 1 million tokens. In src/pkw/metrics/ implement retrieval top-1 (report gallery size), mKNN (k = 10), linear CKA, relative residual, and rollout cosine and MSE per horizon. Tests on synthetic data: Y = s X R + b must recover R and s within 1e-4 without noise; cover d_s > d_t and d_s < d_t; controls must score near chance. Pure torch, CPU-friendly.
```

### S3 World model

```text
You are session S3 (World model) in worktree ../pkw-s3 on branch feat/wm. Read CLAUDE.md and docs/HANDOFF.md (E0). Using third_party/dino_wm, download the PushT dataset and checkpoint first, then PointMaze and Wall (ask before any download over 20 GB). Reproduce CEM planning and compare success rates with the DINO-WM paper; log success with episode counts and time per episode in docs/EXPERIMENTS.md. Write configs/recipient.yaml: DINOv2 variant, feature size, input resolution, patch grid, which tokens the predictor consumes, normalization. Implement src/pkw/wm/ conforming to WorldModel (encode_native, rollout, plan), with a hook that accepts a TokenGrid from any encoder after a LatentMap. Test: an identity map reproduces native numbers.
```

### S4 Active vision

```text
You are session S4 (Active vision) in worktree ../pkw-s4 on branch feat/active. Read CLAUDE.md, docs/HANDOFF.md (E2) and the CanViT-eval repo for its viewing policies. In src/pkw/active/ build CanViT-B's canvas from t glimpses of a frame with canvit-pytorch, for three glimpse orders: C2F, EG-C2F and seeded random. Set the canvas grid to the recipient grid and return a TokenGrid; record the fraction of pixels seen at each t. Support incremental updates that keep the canvas state across MPC steps. Tests: t = 0 matches S1's CanViT encoder output, determinism per seed, pixels seen non-decreasing in t.
```

### S5 Runs

```text
You are session S5 (Runs) in worktree ../pkw-s5 on branch feat/runs. Read CLAUDE.md and docs/HANDOFF.md (Experiments, Splits). Implement src/pkw/run/ and configs/exp/ for e1_rollout, e1_plan and e2_glimpse. Each run takes a config (donor, layer, map, task, seeds, episodes), loads cached features or encodes on the fly, fits or loads its map from results/maps/, and writes results/{exp}/{run_id}/. Add a sweep launcher that prints the job list and estimated GPU hours, then waits for approval. Write one summary CSV per experiment. Never select anything on test.
```

### S6 Report

```text
You are session S6 (Report) in worktree ../pkw-s6 on branch feat/report. Read CLAUDE.md and docs/HANDOFF.md (Publication plan). From results/, build: retention bars (donor by map by task, with intervals), error vs horizon curves, a geometry vs function scatter with Spearman correlation, and success vs glimpses curves. Write a GIF renderer for planning episodes that overlays glimpse boxes on env frames. Draft docs/blog/post1.md from E1 results. Plain style, no em dashes, every number with its episode count and interval.
```
