# Final report (IEEE double-column)

`main.tex` includes one file per section from `sections/`, so four people can edit in parallel. References are in
`refs.bib`, figures in `figures/`.

- **Overleaf:** upload the whole `report/` folder and compile `main.tex`.
- **Locally:** `tectonic main.tex` or `latexmk -pdf main.tex`.

The current draft is 7 pages including references. The step 3c figure and table will add about half a page, so we
are under the 8-page limit.

## Open items before submitting

Red `[...]` text in the PDF comes from `\todo{}`. Search for `\todo` to find every item.

- [ ] **Step 3c** (`RUN_FRONTIER.md`): Fig. 4 and Table II in `sections/results.tex` (subsection "Image quality at
      equal reward"). Keep one of the two prepared paragraphs (A or B). Then fill the sentences in the abstract,
      discussion and conclusion.
- [ ] **References marked `CHECK` in `refs.bib`:** authors of FewStepRL (arXiv 2611.08240), SDPO (2411.11727) and
      TempFlow-GRPO (2508.04324). Also check every other entry once.
- [ ] **Repository link** in `sections/conclusion.tex`.
- [ ] Make `\todo` empty in `main.tex` (the commented line there), and compile once more.
- [ ] Everyone reads the whole paper once.

## Where the numbers come from

| Text | Source |
|---|---|
| Reproduction (VI-A) | `step-1-2-results/baselines.md` |
| Reliability, γ (VI-B), Fig. 2 | `step-1-2-results/reliability.md`, `results_ctm/fig_reliability_ctm.png` |
| Table I, speed (VI-C) | `report_figures/comparison.md`, `report_figures/speed.md` (`python experiments/report_tables.py`) |
| Fig. 3, Fig. 5 | `report_figures/reward_vs_calls_main.png`, `report_figures/samples_grid.png` |
| Per-seed FIDs (VI-D) | `final.json` of each run in `step-3-main-results/` |
| EDM controller (VII), Table III | `docs/04_edm_stage.md` |
