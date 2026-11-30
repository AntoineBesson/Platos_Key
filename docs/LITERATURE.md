# Week 1 literature check (30 Nov 2026)

Question: has anyone already moved a foreign encoder's features into a frozen world model with a closed-form map and measured planning, or planned from an active-vision canvas?

**Answer so far: no direct overlap found.** No source fits a rotation (or any closed-form map) from a donor encoder into DINOv2 space and then plans with a frozen DINO-WM, and nothing plans from a CanViT canvas. But the setting is getting crowded, and one paper is close enough that we must cite it and position against it.

Caveat: summaries below come from abstracts or partial reads (several pages were truncated or rate limited). Read the full texts of the first two before freezing hypotheses.

## Must cite and position against

| Work | What it does | Overlap | What it means for us |
| --- | --- | --- | --- |
| [Platonic Representation Hypothesis on World Models](https://arxiv.org/abs/2608.23720) (Li, Ma, Xiong, Chen, Zhang; HKUST-GZ; ~Aug 2026) | DINO-WM-style predictors on frozen DINOv2-S/B/L/G, SigLIP, MAE, ResNet18; PointMaze, Wall, PushT, Rope, Granular; CEM planning. Measures mKNN convergence of predictor latents, and stitches predictor stacks of two trained WMs at depth 3 with trained MLP adapters (PointMaze, Wall). | **High on setting**, none on method: no closed-form map, no encoder swap into a frozen WM, no DINOv3, SigLIP 2, V-JEPA 2 or CanViT, no glimpses. | Closest prior work. Their stitching numbers (for example MAE+SigLIP: Wall 0.00) and their remark that latent-MSE cost mis-ranks CEM candidates when geometry is distorted directly inform H1 and H2. Add as a related-work anchor and possibly reuse their per-encoder WM checkpoints as an extra "retrained predictor" upper bound if released. |
| [ARC-Bench: closed-loop replanning masks broken action ranking in frozen JEPA world models](https://arxiv.org/abs/2609.05461) (Zhang, Li; ~Sep 2026) | Audits whether frozen JEPA-WM latent distances rank actions correctly. Swaps DINOv2 for V-JEPA 1/2 (predictor retrained). PointMaze and PushT CEM success drops as replan interval grows (89.6% to 61.8%, 36.1% to 12.5%). | Medium on setting, none on method. | Closed-loop success can hide broken rankings. Proposal: add an action-ranking metric (rank correlation of latent cost vs true cost over CEM candidates) next to planning success in E1, and report open-loop plus replan-interval variants. |

## Supporting the premise

| Work | Relevance |
| --- | --- |
| [Proving and Improving the PRH with JEPAs](https://arxiv.org/abs/2610.39302) (Balestriero, LeCun; 29 Oct 2026) | Theorem: JEPAs with "good views" learn the same representation up to a rotation. Mostly geometric evidence (mKNN, retrieval) plus a one-rotation captioner. Explicitly does not cover JEPAs used as world models (identity predictor). Our E1 tests exactly that gap. |
| [PRH in Jacobian-space](https://arxiv.org/abs/2611.33304) (Murphy, Brostow; 24 Nov 2026) | A single rotation fitted on some words maps one model's J-space to another's and generalizes to unseen words; transfers into a VLM's patch tokens. Output-level, no world models. |
| [Perception Stitching](https://arxiv.org/abs/2406.19971) (Jian et al.; 2024) | Zero-shot encoder swap into visuomotor policies via relative representations; observes encoder latents differ by roughly rotation, reflection, scale and translation. No world model, no planning. |
| [Hazy Research, Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (25 Nov 2026) and [a 30 Nov recap](https://rundatarun.io/p/last-30-days-platos-key) | LLM-only, functional. Recap gives self-swap ceiling 55% and random or shuffled controls at 0.6% to 2.2%; no paper out as of 27 Nov. |

## Adjacent, low overlap

- [The Content-Geometry Tradeoff in World Models](https://arxiv.org/abs/2611.35007) (Ren, Wang, Hoang, Kuang, LeCun; 19 Nov 2026): trains JEPA WMs with variance regularization; argues latent geometry matters for planning. Useful framing for H2.
- [Train to Stitch](https://arxiv.org/abs/2610.19401) (Malhotra et al.; Oct 2026): training-time topological regularizer for swappable autoencoders. Not post hoc.
- [JEPA-Bisim / invariant representations for JEPA WMs](https://arxiv.org/abs/2602.18639) (Toso et al.; Feb 2026): trained head on frozen DINOv2 for DINO-WM robustness on PointMaze.
- [VIGOR](https://arxiv.org/abs/2610.02801) (Oct 2026): augmentation consistency in TD-MPC2 and DreamerV3. No encoder swap.
- [SAPS](https://arxiv.org/abs/2503.01881), [R3L](https://arxiv.org/abs/2404.12917), [Latent Space Translation](https://arxiv.org/abs/2311.00664): already in the handoff.

## Not yet read (retry)

- [mrtanke/dino-wm-representation-study](https://github.com/mrtanke/dino-wm-representation-study) (Mar 2026 branch): a DINO-WM representation study repo; rate limited twice. Most important unread item.
- The AGI Hunt write-up of the image-model X post: fetch failed, so the X post details (gallery size, pooling) are still unverified.
- CanViT: no world-model or planning use found; E2 still looks open.
