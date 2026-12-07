# Experiment 2 — protocol for the GPU steps (draft, not frozen)

> **Status: DRAFT.** The selection rules below are agreed (PLAN.md, decisions D2–D3, 2026-12-06).
> The chosen settings are filled in after the S-gene validation sweep (step 8). After that, this
> file is frozen and the test pairs are run **once**.

## In short

Fine-tuned STACK has settings that must be chosen: how long to train, which parts of STACK to
adapt, and how strongly to push the two prompt orders to agree. We choose them by trying several
settings on **validation pairs** (a practice set built inside the training pairs, the same way as
the test set) and keeping the best by our main error measure, wMSE. Once chosen, the settings are
written here and frozen, and only then are the test pairs predicted, once. That way the test
results are not tuned to the test set.

## Technical details

### Fixed in advance (not tuned)
- **Fine-tuning recipe** (D2, from Study 1, `origin/Soo:results/cellline/full/METHODS.md` §4C):
  - LoRA rank 8, alpha 16;
  - STACK's post-training loss, with the frozen base model as teacher;
  - AdamW, lr 3e-4, cosine schedule with 10% warm-up, weight decay 0.01;
  - the classifier f_CLS frozen.
- **Windows:** prompt = cells of gene A (single), query = cells of gene B (single), truth = cells
  of A+B. Every training pair is used in **both orders**.
- **Data:** training doubles of the seed only (`splits/compositional/s_gene_seed{k}_val_conditions.csv`
  for the sweep, `s_gene_seed{k}_conditions.csv` for the final run), plus all singles and controls.
- **Generation for scoring:** median of 2 draws, paired seeds, both `raw` and `diff` saved.
- **S-all (frozen STACK, no validation set):** "diff" is the main output, fixed in advance; "raw"
  is reported alongside.

### Chosen on S-gene validation (D3)
- **Selection score:** median wMSE over validation pairs, HVG panel, halves mode, averaged over the
  5 seeds (the same number as EVALUATION.md section 3). Ties go to the simpler setting (fewer steps,
  smaller scope, λ = 0).
- **Per-seed results are logged** to catch instability. Ridge varied a lot across seeds on
  validation (HEADLINE.md 3a).
- **Grid** (to be confirmed with Reet before step 8):

  | setting | candidates |
  |---|---|
  | training steps (validation every few hundred; best step kept) | up to a few thousand (e.g. 1k / 2k / 4k) |
  | LoRA scope | final block · all cross-cell attention |
  | output | raw · diff |
  | order-consistency weight λ (Q5 only) | 0 · small · large |

### Chosen settings (filled in after the sweep)

| setting | value | validation wMSE |
|---|---|---|
| steps | — | — |
| scope | — | — |
| output | — | — |
| λ (Q5) | — | — |

Frozen on: — · by: —
