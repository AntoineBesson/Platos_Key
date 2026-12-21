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
| `data/audit/` | Summaries rebuilt after the audit reruns, controls, probes, E3, GPU hours; copied unchanged from the cluster 20 Dec 2026 (`SHA256SUMS`) | Done |
| `data/s5/` | S5 summary files copied 7 Dec 2026 (still the source of the ADE20K and pose-probe numbers) | Done |
| `scripts/make_figure_data.py` | Writes `figures/data/` from `data/s5/` and prints every interval and correlation quoted in Results (standard library only) | Done |
| `refs.bib` | References; 2026 entries checked against arXiv on 3 Dec 2026 | Done |

Rules for the next rounds: no number without its episode count and interval (CLAUDE.md rule 9),
results figures are built from `data/audit/` and `data/s5/` with `python3 scripts/make_figure_data.py`, and every `\todo` and `\stub` is gone
before submission (`grep -rn 'todo\|stub' sections`).

## State (20 Dec 2026)

Every `\todo` is resolved: audit reruns (V-JEPA 2, E2 per-frame viewpoints), controls (a) to (i),
E3 (negative result), the half-epoch ceiling and GPU hours are in. E2 closed loop is listed as
future work (section 6.3), not run. The film-strip figure was dropped. Remaining `\stub`s: none.
