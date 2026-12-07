# S6 report: arXiv note draft

LaTeX source of the short arXiv note (handoff, publication plan). Owned by session S6.

Build: `make` (needs pdflatex, bibtex and latexmk; on Debian or Ubuntu:
`apt-get install texlive-latex-recommended texlive-latex-extra texlive-fonts-recommended texlive-science latexmk`).
Output: `main.pdf`, committed so the draft can be read on GitHub; rebuild and commit it with every source change.

| File | Content | State (7 Dec 2026) |
| --- | --- | --- |
| `main.tex`, `macros.tex` | Document, notation, `\stub`, `\todo` and `\placeholder` macros | Done |
| `sections/01_introduction.tex` | Introduction, RQ1 to RQ5, positioning, contributions, Figure 1 | Draft, round 2 |
| `sections/02_related_work.tex` | Five paragraphs | Draft, round 4 |
| `sections/03_method.tex` | Recipient, function vs geometry (2x2 taxonomy), donors, maps, CanViT canvas | Draft, round 2 |
| `sections/04_experiments.tex` | Tasks, splits, E0, E1, readout tests, E2 (open and closed loop), E3, controls after review, statistics, hypotheses, run history and design choices, deviations, compute | Draft, round 3 (methods pass, 4 Dec) |
| `sections/05_results.tex` | E0, E1, rollouts and ranking, RQ2 with readouts, E2 open loop; verdicts on H1 to H4 | Draft, round 4 (results pass, 7 Dec); E2 closed loop and E3 not run |
| `sections/06_discussion.tex`, `07_conclusion.tex` | Discussion, limitations, conclusion; abstract in `main.tex` | Draft, round 4 |
| `sections/A_appendix.tex` | Recipient spec (done), map hyperparameters and run index (stubs) | Partial |
| `figures/pipeline.tex`, `figures/glimpses.tex` | TikZ method diagrams, no data | Done |
| `figures/e1_success.tex`, `rollouts.tex`, `rq2.tex`, `geomfunc.tex`, `e2_curves.tex`, `style.tex` | pgfplots result figures reading `figures/data/*.dat` | Done |
| `data/s5/` | S5 summary files copied 7 Dec 2026 (source of every result number) | Done |
| `scripts/make_figure_data.py` | Writes `figures/data/` from `data/s5/` and prints every interval and correlation quoted in Results (standard library only) | Done |
| `refs.bib` | References; 2026 entries checked against arXiv on 3 Dec 2026 | Done |

Rules for the next rounds: no number without its episode count and interval (CLAUDE.md rule 9),
results figures are built from `data/s5/` with `python3 scripts/make_figure_data.py`, and every `\todo` and `\stub` is gone
before submission (`grep -rn 'todo\|stub' sections`).

## Open TODOs in the written sections (round 2, 3 Dec 2026)

Cluster time for these is allocated later (Antoine, 3 Dec 2026); they stay open until the report is completed.

| Where | What |
| --- | --- |
| 01 contributions | Read `mrtanke/dino-wm-representation-study` and redo the CanViT search before claiming "first" |
| 04.2 | Fix the planning-val seeds |
| 04.4 | Floors for V-JEPA 2 and CanViT, or keep the limit |
| 04.4 | Rollouts against mapped targets; ranking with full and proprio-only cost (rollout rerun) |
| 04.4 | PushT object-mask readout with the E1 maps |
| 04.5 | Closed-loop E2 map choice on planning val |
| 04.6 | E3: IntPhys download size, tubelet pairing |
| 04.7 | Status of controls (a) to (i): noise calibration, positive control, donor ceiling, WM-trained map, E2 low-res and floor, floors, rollouts, masks, cross-domain |
| 04.10 | Middle-layer sweep |
| 05 | Paired differences with intervals and the C2F curve on seeds 103 to 108 (need per-episode logs); ranking intervals (full rollout summary); mapped-target ratio; pose readout on map outputs (`--mapped-own`, ~0.2 GPU h) |
| 05 | E2 closed loop, E3, film strip figure (not run) |
| 04.11 | GPU-hour totals |
