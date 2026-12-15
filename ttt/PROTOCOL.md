# Study 4 on Norman: protocol, fixed before any validation or test result

Written 22 November 2026, after the 3-double pilot (`results/ttt/norman_pilot3`) and before
any run of `scripts/norman_ttt.py`. Changes after this point are listed at the end, with
reasons.

## Question

Does test-time training (TTT) improve STACK's prediction of Norman double perturbations
over three alternatives?
- Frozen STACK (ICL).
- One adapter shared by every pair and trained on all training doubles.
- The same TTT run on random unrelated pairs.

## Splits

- **Test.** The 26 held-out doubles of `splits/norman2019_conditions.csv` (seed 0). They are
  scored once, with the settings frozen below.
- **Validation.** 21 doubles carved from the 105 training doubles by `scripts/norman_baselines.py
  --validation` (seed 0). That run drops the test doubles' cells entirely. All tuning uses
  validation only. For a validation run, the training doubles are the other 84.
- **Single-perturbation cells.** Split into an adapt half and an infer half (seed 0).
  Training windows draw on the adapt half and predictions start from the infer half. The
  held-out pair's own infer cells enter TTT only through masked reconstruction.

## Arms

The six arms are {frozen, shared} × {no TTT, TTT on neighbours, TTT on random pairs}:

| | no TTT | TTT on neighbours | TTT on random pairs |
|---|---|---|---|
| frozen STACK | `icl` | `ttt` | `ttt_random` |
| shared adapter | `shared` | `shared_ttt` | `shared_ttt_random` |

- **Neighbours** are the training doubles that share a gene with the held-out pair, in
  both prompt orders.
- **Random pairs** are as many training doubles sharing no gene with it, drawn with a seed.
  Both TTT arms add the null task and masked reconstruction of the pair's own single cells.
  They use the same number of tasks, steps and seeds.
- **Starting points.** The shared adapter is the task-format fine-tuning that Akyürek et
  al.'s TTT starts from (`marc/README.md`, `base_checkpoint_dir` "finetuned path"). TTT
  restores it after every pair.
- **References with no model:** the query cells (both prompt orders, and one order), the
  additive baseline, the technical and interpolated duplicates, and the mean and control
  baselines.

## Scoring

- **Headline: diff.** The prediction is the observed query profile, plus STACK's output
  with the prompt, minus its output with a control prompt, with seeds paired. Arc's own
  tutorial (`notebooks/tutorial-predict.ipynb` in ArcInstitute/stack) makes the same
  correction: "To remove artifacts from differential expression predictions, we apply a
  synthetic control approach using control T cells as the reference." Raw scores are
  reported alongside.
- **Primary metric: wMSE.** This is Miller et al.'s DE-weighted mean squared error; lower is
  better. It is computed on the STACK gene panel (11,789 genes), diff-scored, with both
  prompt orders combined by median of medians. It was chosen because it is sensitive to
  scale and is the best calibrated of our metrics on this panel: the interpolated duplicate
  closes 0.86 of its gap, against 0.42 for Pearson Δctrl.
- **Secondary:** Pearson Δctrl, Pearson Δpert and MSE on both panels, and T = 5 against T = 1.

## Tuning on validation (T = 1, 2 draws)

**Fixed settings.** These follow Akyürek et al.'s code (`marc/configs/ttt/8B_lora_single_device.yaml`
and `marc/test_time_train.py`):
- AdamW with weight decay 0.01;
- a cosine schedule with linear warmup over the first 10% of steps;
- LoRA alpha 16 and rank 8;
- f_CLS frozen (version 1 trained it alongside; see Changes);
- the null task on.

**Steps:**
1. **Shared adapter.** Try scope {final block + decoder, cross-cell attention in all layers +
   decoder} × learning rate {1e-4, 3e-4}, each for 2,000 steps. Select the setting with the
   lowest median validation wMSE of `shared_T1_diff`.
2. **TTT learning rate.** With the selected scope, try {3e-5, 1e-4, 3e-4} at 50 steps, separately
   for `shared_ttt` (from the selected shared adapter) and for `ttt` (from frozen STACK).
3. **TTT steps.** For each of those two arms, run 250 steps at its better learning rate.
   Each arm keeps whichever of its four settings has the lowest median validation wMSE.
   The random-pair arms copy their neighbour arm's settings.

**Ties.** A setting within 1% of the best goes to the cheaper option: fewer steps, then
the smaller scope.

## Test run

One run of the six arms on the 26 test doubles, with the selected settings. Every arm is
generated at T = 1; `icl`, `shared`, `ttt` and `shared_ttt` are also generated at T = 5.
Each prediction uses 2 draws.

## Reporting

- **Medians and paired differences.** Report the median over pairs for every arm and every
  reference. For each comparison below, give the paired per-pair difference in wMSE, with a
  bootstrap 95% interval (10,000 resamples of pairs) and the number of pairs that improved.
  - `shared_ttt − shared`, `shared_ttt − shared_ttt_random`;
  - `ttt − icl`, `ttt − ttt_random`;
  - `shared − icl`;
  - every STACK arm minus the both-orders query cells, and minus the additive baseline.
- **Pair subsets.** Report each comparison on three sets:
  - all 26 pairs;
  - the 23 pairs left after removing the pilot pairs (AHR+FEV, AHR+KLF1 and BPGM+SAMD1);
  - the 9 non-additive pairs. These are fixed now as the largest additive residuals by wMSE
    in `results/norman_baselines`: DUSP9+SNAI1, DUSP9+PRTG, JUN+CEBPA, AHR+FEV, KLF1+COL2A1,
    CBL+PTPN12, BPGM+SAMD1, MAP2K6+SPI1 and AHR+KLF1. All three pilot pairs are in it.
- **Gain against the linear baseline's error.** This is the spec's test: the Spearman
  correlation across pairs between the TTT gain in wMSE (`shared` minus `shared_ttt`, and
  `icl` minus `ttt`) and the additive baseline's wMSE.
- **Cost:** seconds per pair and arm, and peak GPU memory.
- **Prompt use (exploratory, added with version 2 before any test result).** For each arm
  and each pair in both prompt orders, take the shift that replacing the control prompt with
  A's cells causes. Report its correlation with A's own effect on A's top 200 genes, and its
  size relative to that effect (`stack_ttt.diagnostics.prompt_use`; README, "What frozen
  STACK does with a Norman prompt").

## What does not port from Akyürek et al.'s code, and what replaces it

- **Leave-one-out over a task's own demonstrations** (`marc/ttt/preprocess.py:120-133`).
  A held-out pair has no demonstrations of its own, so its neighbouring training pairs
  take their place, one practice window each.
- **Loss on every in-context demonstration's output** (their torchtune fork). A STACK
  window holds one prompt condition, not a sequence of demonstrations.
- **Geometric and colour augmentations applied to whole tasks** (`preprocess.py:135-142`).
  Each window resamples and reshuffles cells instead, and the prompt–query swap leaves the
  joint target unchanged.
- **Up to 250 augmented tasks per test task, 2 epochs at batch size 2**
  (`preprocess.py:196`, `marc/README.md`). Here the budget is a number of steps over
  freshly drawn windows, and it is tuned.
- **Voting within each transformation, then across transformations**
  (`marc/arclib/voting.py`). Here, per gene, take the median over draws within each
  prompt order, then over the orders.
- **LoRA settings.** Theirs is rank 64 to 128 on q, v and the MLP of every layer. The spec
  puts LoRA on STACK's decoder and final block. Its ablation, cross-cell attention in every
  layer, is the nearest STACK analogue and is in the tuning grid.

## Changes after this point

The first two changes were made before any validation score. The third was made after
stage 1's scores but before any TTT result, and changes no setting or rule. The fourth
(version 2) was made after version 1's stage 1 and its 50-step TTT scores. The test set is
still untouched, and no selection rule changed.

- **2026-11-22: a workaround for small query sets.** arc-stack 0.1.3 fills a short
  window with at most one extra copy of the query cells. A query set smaller than half
  a window's query slots therefore raised IndexError; one validation pair has 81 infer
  cells. `predict.generate` now repeats such a set until it fills a window and keeps the
  first copy's generated cells. Larger query sets run exactly as before.
- **2026-11-23: a validation loss curve for the shared adapter.** The course report asks
  for training and validation loss curves (as the `182-clear-research-paper` skill reads
  the course rules). In the validation run, training the shared adapter now records its
  loss every 200 steps, in eval mode, on fixed windows:
  - one window per task of the 21 validation doubles, in both orders;
  - the same for 21 training doubles chosen with the run's seed, as a comparable
    training curve.

  The training run is the same with or without the curve, because the curve's random
  draws are kept apart from training's (tested).

  The validation doubles' cells are loaded for this curve only. No pool or training task
  may use them (asserted), and the test run still never loads the test doubles.

  The curve is a diagnostic, not a selection or early-stopping rule. The 2,000 steps and
  the wMSE selection rule stand. The first setting (final block, 1e-4) is rerun from
  scratch so that all four settings have the curve; its earlier adapter and 20 pairs
  were set aside unscored.
- **2026-11-23: fresh adapters start from the run's seed.**
  - **The problem:** `adapt()` re-initialised LoRA A from torch's global generator before
    seeding it. A `ttt` or `ttt_random` pair's starting adapter therefore depended on
    whatever ran before it in the process, so a resumed run started differently from an
    uninterrupted one.
  - **The fix:** it now seeds first (tested).
  - **Scope:** stage 1's shared adapters were trained before this change. Every TTT run,
    and the test run's shared adapter, use the new initialisation.

- **2026-11-23: version 2, after reading STACK's paper and code.** All validation is redone
  in `results/ttt/val_v2`. Version 1 (`results/ttt/val`) stays as the comparison in which
  true targets were revealed.
  - **Revealed slots hold prompt cells.**
    - What changed: adaptation windows now reveal more cells of the prompt's condition
      after the prompt (`--reveal prompt`), drawn with the prompt cells as one sample. That
      is A's cells for a pair task and control cells for the null task, and those cells are
      the reconstruction targets of their slots (tested).
    - Why: STACK's post-training reveals true cells there, which share the prompt's
      condition, and its inference fills those slots with prompt cells. Version 1 revealed
      true A+B cells, which inference never shows, so an adapter could read the target from
      them.
  - **f_CLS is frozen.**
    - At T = 1 it plays no part, because every cell is replaced in one step.
    - Trained on these windows, it would learn to tell A's cells from the query positions'
      outputs. For T > 1, STACK's generation keeps first the cells f_CLS scores as most
      like the prompt (read from the code, not measured).
  - **Renamed genes are mapped in.** 713 Norman genes that HGNC has renamed are moved into
    the vocabulary slots they were missing from (`stack_robustness.genes.vocabulary_aliases`).
    Without this, STACK never sees 2.4% of Norman's counts. The scoring genes and the truth
    are unchanged.
  - **The TTT learning rates add 3e-4,** marc's config value. In version 1, the best rate
    sat at the top of its grid both in stage 1 (both scopes) and for `ttt` at 50 steps, so
    a null result could have been under-training.
  - **Unchanged, and why:**
    - Prompt size: prompts of 333 or more cells and smaller ones gave the same prompt
      statistic.
    - The T = 1 headline: this protocol fixes it.
    - The frozen teacher: Arc's README calls its procedure frozen-teacher fine-tuning, and
      2,000 steps would see at most 4 teacher updates.
    - No confidence filtering: the paper states one only for Perturb Sapiens.
    - Adapters instead of full fine-tuning: that is the TTT recipe.

## Decisions taken by these rules

- **Version 2's first job (2026-11-23).**
  - **Scores:** the shared adapter (final block, 3e-4) scored 0.0177 under the
    inference-consistent layout, against 0.0163 in version 1. Its prompt correlation fell
    from +0.67 to +0.58, and its shift from 31% to 24% of A's effect. Frozen STACK with the
    renamed genes scored 0.0250, against 0.0260.
  - **Confound:** the layout and the renaming are confounded here. A validation-only run
    (`results/ttt/val_v2_target`: target reveal, renaming on) separates them.
    - *Correction (2026-11-24):* version 2 also froze f_CLS, so three things changed from
      version 1, not two. The target-reveal run keeps version 2's renaming and frozen
      f_CLS, so it isolates the layout only. The renaming and f_CLS stay confounded with
      each other.
  - **Decision:** prompt reveal stays primary, as registered. Target reveal is validation
    only, and is not a test condition unless it is added here before any test score exists.
  - **The proposal:** it specifies STACK's energy-distance alignment objective on (prompt,
    query, target) windows. Version 2 keeps that objective on the query positions and
    changes only what the revealed slots show, which the proposal does not fix.

- **Stage 1 (2026-11-23): final block + decoder, learning rate 3e-4.** Median validation
  wMSE of `shared_T1_diff` over the 21 validation doubles, 2,000 steps each:

  | scope | lr 1e-4 | lr 3e-4 |
  |---|---|---|
  | final block + decoder | 0.01959 | 0.01629 |
  | cross-cell attention in all layers + decoder | 0.01696 | 0.01615 |

  - **The tie:** cross-cell attention at 3e-4 is best, but the final block at 3e-4 is only
    0.91% above it, so the tie rule picks the smaller scope.
  - **Run-to-run noise:** training on the GPU is not bit-reproducible. Rerunning the final
    block at 1e-4 moved its median over the same 20 pairs by 1.1%. Per pair, the change was
    0.7% at the median and 3.7% at most. Gaps under about 1% are therefore within this
    noise.
  - **For reference:** frozen STACK (`icl_T1_diff`) scored 0.0260, the both-orders query
    cells 0.0222, and the additive baseline 0.0094.

- **Version 2, stage 1 (2026-11-24): cross-cell attention in all layers + decoder, learning
  rate 3e-4.** Median validation wMSE of `shared_T1_diff`, 2,000 steps each:

  | scope | lr 1e-4 | lr 3e-4 |
  |---|---|---|
  | final block + decoder | 0.02036 | 0.01773 |
  | cross-cell attention in all layers + decoder | 0.01789 | 0.01668 |

  - **No tie:** the next best, the final block at 3e-4, is 6.3% above the best.
  - **Against version 1:** every setting is worse, by 3% (all layers, 3e-4) to 9% (final
    block, 3e-4).

- **Version 2, stage 2 (2026-11-24).** Median validation wMSE, from the selected shared
  adapter for `shared_ttt` and from frozen STACK for `ttt`:

  | arm | 3e-5, 50 steps | 1e-4, 50 steps | 3e-4, 50 steps | 250 steps at the better rate |
  |---|---|---|---|---|
  | `ttt` | 0.02312 | 0.02256 | 0.02297 | 0.02231 (1e-4) |
  | `shared_ttt` | 0.01633 | 0.01615 | 0.01594 | 0.01544 (3e-4) |

  - **Both arms keep 250 steps:** 50 steps is 1.2% above for `ttt` and 3.2% above for
    `shared_ttt`, both outside the 1% tie. `ttt`'s margin is about the run-to-run noise.
  - **The random-pair arms** copy these settings.

- **No second test condition.** No condition was added before the test score existed (the
  test run ended at 06:07 on 24 November). Target reveal stays validation only.

- **The test run (2026-11-24)** used the settings above, once, on the 26 test doubles. The
  shared adapter was retrained on all 105 training doubles. Results are in the README
  ("Result on the 26 test doubles") and `results/ttt/test_v2/analysis.md`.

- **The layout run (2026-11-24, validation only).** The shared adapter on the final block at
  3e-4, the same 21 validation doubles, median wMSE of `shared_T1_diff`:

  | run | revealed slots | renamed genes | f_CLS | wMSE |
  |---|---|---|---|---|
  | version 1 | true A+B cells | no | trained | 0.01629 |
  | version 2 with version 1's layout (`results/ttt/val_v2_target`) | true A+B cells | yes | frozen | 0.01668 |
  | version 2 | prompt cells | yes | frozen | 0.01773 |

  - **The layout accounts for most of version 2's gap.** With the layout alone changed, the
    error rises 6.3%; from version 1, the total rise is 8.8%.
  - **The renaming and frozen f_CLS** add the other 2.4%, and they stay confounded with each
    other.
  - **Noise:** each is one training run, against run-to-run noise of about 1.1%.
  - **Status:** version 2 stays the registered and tested version. A test run with version 1's
    layout would now be exploratory, because the test scores exist.

- **Two exploratory variants (2026-11-24, validation only).** The team's paper draft describes
  Experiment 4 with two choices this study did not make. Each is run as a one-change variant
  of the registered TTT arms, after the test run, on the 21 validation doubles:
  - **Energy distance alone** (`--ttt-loss ed`). The TTT arms keep only STACK's
    energy-distance terms (gene space and teacher embeddings, scaled as upstream scales them)
    and drop reconstruction, sliced Wasserstein and the classifier term. The tasks stay the
    same, so the pair's own prompt-only windows now give no gradient. With f_CLS frozen, the
    classifier term never reached the adapters anyway. The shared adapter keeps the full loss.
  - **Nearest pairs in STACK's embedding space** (`--neighbours knn`). H(g*) becomes the k
    training doubles whose e(a) + e(b) has the highest cosine similarity to e(A) + e(B).
    e(g) is frozen STACK's mean embedding of single g's infer-half cells minus that of the
    control infer-half cells (`src/stack_ttt/retrieval.py`, the teacher's embedding path). k
    is the number of gene-sharing neighbours, so the task counts match.
  - **Settings** are copied from the registered validation runs: `ttt_lr3e-4_steps250` for
    `shared_ttt` and `ttt_lr1e-4_steps250` for `ttt`. The random-pair arms run at the same
    settings for comparison. Outputs are in `results/ttt/val_v2_variants/`.
  - **How they are read**, fixed before any result: median wMSE (`stack_genes`, diff, T = 1),
    the paired per-pair median difference with a bootstrap 95% interval (10,000 resamples),
    and wins out of 21 with differences within 1% counted as ties, against about 1.1%
    run-to-run noise (`scripts/compare_variants.py`). Neither replaces a registered arm, and
    a test run of either would be exploratory.

- **Exploratory round 2: training on the average profile (2026-12-07, validation only).**
  - **Why:** on the 21 validation doubles, the shared adapter predicts the direction of a
    pair's change but not its size. Its predicted shift from the query cells has a median
    cosine of 0.74 with the true shift, but projects onto the additive shift at 0.32. Rescaled
    per pair by the best factor in hindsight, its median wMSE would drop from 0.0167 to
    0.0097 (additive baseline: 0.0094). One factor fitted with each pair left out gives only
    0.0150, so the right size varies by pair, which is what per-pair training could supply.
    STACK's energy distance compares single cells over 1,000 genes, where cell-to-cell noise
    swamps an error in the mean, so the loss barely penalizes a shift of the wrong size.
    (Analysis: `scripts/diagnose_shift.py`.)
  - **Two changes, each a flag, for the TTT arms only** (the shared adapter is the registered
    validation one, loaded from its file):
    - `--mean-weight W` adds W times `objective.pseudobulk_loss`: the squared difference,
      averaged over genes, between the log profiles log1p(1e4 x mean share) of the predicted
      and the target cells of each window.
    - `--own-tasks` adds tasks built from the pair's own singles (`tasks.own_tasks`): each
      single's cells prompting control cells, with that single as the target, and a control
      prompt on each single's cells, with the same single as the target. Both use the
      singles' adapt cells only, split in two, so no cell is both input and target.
  - **Runs**, all with the settings of `ttt_lr3e-4_steps250` (shared_ttt, 250 steps at 3e-4):
    the pseudobulk term alone, the own tasks alone, both, and both with random pairs in place
    of the neighbours. W is set from a 2-pair smoke run's loss sizes, before any validation
    score is read: W times the pseudobulk loss should start at about a third of the pair
    tasks' loss. Outputs are in `results/ttt/val_v2_round2/`.
  - **W = 100**, set on 2026-12-07 from the smoke run (2 pairs, 25 steps, own tasks, W = 1),
    before any round-2 score existed. Averaged over the first fifth of their steps, the pair
    tasks' loss started at 0.82 and 2.79 and their pseudobulk loss at 0.0044 and 0.0075, so
    a third of the mean pair loss over the mean pseudobulk loss is 1.80 / 3 / 0.0060 = 100.
    Those start values average only a few steps each. The registered run's pair tasks start
    at a median of 3.72 over its 20 pairs that have them, which would give about 200. So as a
    check on W, the run with both changes is repeated at W = 300
    (`own_mean_shared_ttt_W300`), read the same way and reported beside the W = 100 run.
  - **Where they ran:** the four TTT runs and the shared-adapter run ran together on a Colab
    A100, with the same code and lockfile (torch 2.15.0+cu132) as the local RTX 4060 that ran
    the registered runs. The registered `shared_ttt` was rerun there as a same-machine control
    (`registered_shared_ttt_colab`), and each TTT variant is also compared with that rerun.
    The W = 300 check ran on the local GPU.
  - **The same changes for the shared adapter**, so a gain can be traced to per-pair training
    or to the loss and tasks: a fifth run trains a new validation shared adapter with the
    pseudobulk term at the same W and every single's own tasks (`--shared-mean-weight W
    --shared-own-tasks`; registered settings otherwise), and scores it alone and with TTT
    (both changes) on top. Output: `results/ttt/val_v2_round2/shared_own_mean/`.
  - **How they are read**, fixed before any result: as the two variants above, against the
    registered `shared_ttt`, `shared` and the additive baseline (`scripts/compare_round2.py`);
    the raw prediction is reported beside the diff one.
  - **A test run** follows only for a variant that beats the registered `shared_ttt` on
    validation with the 95% interval above zero and on at least 14 of 21 pairs. It is
    registered here before it runs, scored once, and reported as exploratory: the test pairs
    have been scored before.
  - **Result on validation (2026-12-07)** (`results/ttt/val_v2_round2/comparison.md` and
    `shift_size.md`). With both changes at W = 100, TTT beats the registered `shared_ttt` by
    a paired median of 0.00085 wMSE (95% interval [0.00031, 0.00163]) and on 15 of 21 pairs,
    so it passes the rule for a test run. Neither change alone passes: the pseudobulk term's
    interval is above zero but it wins 13, and the own tasks' interval includes zero. W = 300
    also passes (18 of 21) but is not distinguishable from W = 100 (12 / 1 / 8, interval
    [-0.00018, 0.00096]). W was fixed by rule before any score, so only W = 100 goes to test.
    The shared adapter trained with both changes is no better than the registered one
    (10 / 2 / 9), so the gain comes from per-pair training, and it needs the neighbours: with
    random pairs instead, both changes lose to the neighbours on 15 of 21 pairs. The
    registered `shared_ttt` rerun on the A100 matches the local run (10 / 3 / 8, interval
    [-0.00053, 0.00036]). The additive baseline still beats every run on 19 of 21 pairs.
  - **A post-hoc finding** (validation, after the results above). In the left-out
    combination q + l s + m s_add of `diagnose_shift.py`, STACK's change gets a weight l of
    0.23 to 0.41 with both changes, against 0.04 to 0.24 for the registered `shared_ttt`, and
    the combination beats the additive baseline on 13 of 21 pairs (paired median 0.00010,
    interval [0.00000, 0.00037]). Shrinking the additive shift alone (l = 0, m fitted on the
    other pairs) does not help: it is worse than the additive baseline on 12 of 21 pairs
    (median -0.00016, interval [-0.00045, 0.00002]), and the combination beats it on 12 of 21
    (median 0.00019, interval [-0.00002, 0.00042]). Fitted once on all 21 validation pairs,
    l = 0.305 and m = 0.852 for the combination, and m0 = 0.961 for the shrunken additive.
  - **Exploratory test run (registered 2026-12-07, before it runs).** `shared_ttt` with both
    changes at W = 100 on the 26 test doubles, from the registered test shared adapter
    (`results/ttt/test_v2/shared_adapter.pt`), with the registered test run's `shared_ttt`
    settings (250 steps at 3e-4, T = 1, 2 draws, seed 0), on the local GPU. Output:
    `results/ttt/test_v2_round2/own_mean_shared_ttt/`. `scripts/compare_round2_test.py` reads
    it once, by the validation rules, against the registered test run's `shared_ttt` and
    `shared` and the additive baseline. It also applies the frozen validation fits to the
    test pairs: the combination (l = 0.305, m = 0.852) against the additive baseline and
    against the shrunken additive (m0 = 0.961), with the combination's STACK term removed
    (l = 0, m = 0.852) as an ablation. All of it is reported as exploratory, because the test
    doubles have been scored before.
  - **Seen before this registration.** A dry run of `compare_round2_test.py`, meant only to
    check the code, used the registered test run's `shared_ttt` predictions in place of the
    new run, so it computed the combination on the test pairs with those predictions: median
    wMSE 0.00566 against the additive baseline's 0.00679 (paired median 0.00024, interval
    [0.00001, 0.00049], 16 / 3 / 7). Neither the shrunken additive nor the ablation was
    computed on test. Because of this, the combination's test result is weaker evidence than
    a clean held-out check; the shrinkage control is the part not yet seen.
  - **Result on the 26 test doubles (read once, 2026-12-07)**
    (`results/ttt/test_v2_round2/comparison.md`). TTT with both changes beats the registered
    `shared_ttt` on test as on validation: paired median 0.00071 wMSE, 95% interval
    [0.00003, 0.00118], 17 of 26 pairs (median wMSE 0.01059 against 0.01078). Its gain over
    the shared adapter grows from 0.00087 (18 of 26) to 0.00125 (22 of 26). The additive
    baseline still wins on 20 of 26 pairs. The post-hoc blend does not hold up. It beats the
    additive baseline (0.00021, interval [0.00001, 0.00053], 17 of 26), as the dry run had
    shown, but not the shrunken additive (0.00004, interval [-0.00012, 0.00041],
    13 / 4 / 9), and removing its STACK term changes nothing (0.00003, interval
    [-0.00018, 0.00069], 12 / 3 / 11; median 0.00567 without it against 0.00580 with it).
    On test, the blend's gain over the additive baseline comes from shrinking the additive
    shift, not from STACK.
  - **Following up the post-hoc finding (validation only, exploratory, registered before
    running).** The blend's gain comes almost entirely from genes outside each pair's top 100
    DE genes (`scripts/blend_analysis.py`), so it may come from STACK pooling genes that move
    together rather than from predicting interactions. Three checks: a STACK-free linear prior
    on genes (`scripts/linear_prior.py`: the additive shift projected on the top directions
    of the training singles' effects) against the STACK blend; and two runs asking whether
    STACK's part of the blend grows, both changes at W = 1000 (`own_mean_shared_ttt_W1000`),
    and both changes at W = 300 predicted with 8 draws instead of 2
    (`own_mean_shared_ttt_W300_draws8`; TTT itself is unchanged). They are read with
    `blend_analysis.py` and `linear_prior.py`; none of them goes to test.
  - **Follow-up results (2026-12-07).** The linear prior, as built, is not a usable control:
    left out, it is worse than the additive baseline on 18 of 21 pairs (median -0.00062,
    interval [-0.00121, -0.00026]). The projected shift points almost the same way as the
    shift itself (median weighted cosine 0.95 at k = 20, the usual choice), so its two
    weights are unstable when a pair is left out. With the test result above settling the
    blend question, it is not rebuilt (`results/ttt/val_v2_round2/linear_prior.md`). Before
    their results existed, the W = 1000 and 8-draw runs were switched to being read mainly
    for TTT's own wMSE, beside W = 100 and W = 300 (`compare_round2.py`).
  - **W = 1000 and 8 draws (validation, 2026-12-07)** (`comparison.md`, `shift_size.md`,
    `blend.md` in `results/ttt/val_v2_round2/`). Raising W keeps lowering TTT's own error:
    median wMSE 0.01518 at W = 100, 0.01325 at W = 300 and 0.01165 at W = 1000, against
    0.01544 for the registered `shared_ttt`. W = 1000 beats the registered `shared_ttt` by a
    paired median of 0.00186 (interval [0.00085, 0.00291], 19 of 21 pairs) and W = 300 by
    0.00046 (interval [0.00021, 0.00069], 16 / 4 / 1). Predicting with 8 draws instead of 2
    changes nothing (-0.00001, interval [-0.00004, 0.00002], 4 / 13 / 4), so sampling noise
    is not what holds TTT back. The predicted change grows (projection on the additive shift
    0.45, against 0.33 for `shared_ttt`) but stays under half the additive one, and the
    additive baseline (0.00935) still beats W = 1000 on 19 of 21 pairs. STACK's weight in
    the blend rises to l = 0.48, but the test result above showed the blend's gain to be
    shrinkage, so the blend is not followed further.
  - **A larger W (validation only, exploratory, registered 2026-12-07 before running).**
    Because TTT's own error fell at each step from W = 100 to 300 to 1000, both changes are
    run at W = 3000 (`own_mean_shared_ttt_W3000`) and W = 10000
    (`own_mean_shared_ttt_W10000`), with the W = 1000 run's settings otherwise, on the local
    GPU. AdamW's updates barely change when the whole loss is scaled, so at W = 10000, where
    the pseudobulk term starts about 30 times the pair tasks' loss, training is close to
    using the pseudobulk term alone. They are read with `compare_round2.py` against W = 1000,
    the registered `shared_ttt` and the additive baseline, and with `diagnose_shift.py
    --round2`. Of W = 1000, 3000 and 10000, the one with the lowest validation median is the
    candidate for any further test run. That run would be a third read of the test pairs, so
    it is not run without its own registration here.
  - **W = 3000 and 10000 (validation, 2026-12-07)** (`comparison.md`, `shift_size.md` in
    `results/ttt/val_v2_round2/`). TTT's own error keeps falling, by less at each step:
    median wMSE 0.01087 at W = 3000 and 0.01049 at W = 10000, against 0.01165 at W = 1000
    and 0.01544 for the registered `shared_ttt`. W = 3000 beats W = 1000 by a paired median
    of 0.00029 (interval [0.00016, 0.00049], 16 / 5 / 0), W = 10000 beats W = 3000 by
    0.00011 (interval [0.00003, 0.00019], 9 / 11 / 1), and W = 10000 beats the registered
    `shared_ttt` by 0.00233 (interval [0.00115, 0.00320], 19 / 0 / 2). The predicted change
    grows only a little (projection on the additive shift 0.48 at W = 3000 and 0.50 at
    W = 10000; its cosine with the true change is 0.76 at all three weights), and the
    additive baseline (0.00935) still beats both on 19 of 21 pairs. By the rule above,
    W = 10000 is the candidate for any further test run; no such run has been registered.
  - **A higher TTT learning rate at W = 10000 (validation only, exploratory, registered
    2026-12-07 before running).** The training tasks' average-profile loss falls by about
    the same amount at W = 1000, 3000 and 10000 (for neighbour pairs, a median 0.0046 over
    the first fifth of the steps and 0.0031 over the last fifth, from `pairs/*.json`), and
    ends above the null task's 0.0021, so the step size, not the weight, may be what limits
    the fit. W = 10000 is therefore run with `--ttt-lr 1e-3` instead of 3e-4
    (`own_mean_shared_ttt_W10000_lr1e-3`), with settings otherwise unchanged, on the local
    GPU. It is read with `compare_round2.py` against W = 10000 at 3e-4, the registered
    `shared_ttt` and the additive baseline, and with `diagnose_shift.py --round2`. A test
    run would again need its own registration here.
  - **Learning rate 1e-3 at W = 10000 (validation, 2026-12-07)** (`comparison.md`,
    `shift_size.md`). Worse: median wMSE 0.01406 against 0.01049 at 3e-4 (paired median
    -0.00018, interval [-0.00108, -0.00000], 5 / 3 / 13), with a smaller predicted change
    (projection 0.38 against 0.50). The training tasks' average-profile loss ends where it
    did at 3e-4 (over the last fifth of the steps, neighbour pairs 0.0030 and the null task
    0.0021), so a larger step does not fit the training tasks better, and the step size is
    not what limits TTT. Whether that level is the noise of averaging one window's cells
    was not measured. W = 10000 at 3e-4 stays the candidate for any further test run.
  - **Third read of the test pairs: W = 10000 (exploratory, registered 2026-12-07 before it
    runs).** `shared_ttt` with both changes at W = 10000, the candidate under the rule
    above, on the 26 test doubles, from the registered test shared adapter
    (`results/ttt/test_v2/shared_adapter.pt`), with the second read's settings otherwise
    (250 steps at 3e-4, own tasks, T = 1, 2 draws, seed 0), on the local GPU. Output:
    `results/ttt/test_v2_round2/own_mean_shared_ttt_W10000/`.
    `scripts/compare_round2_test_W10000.py` reads it once, by the validation rules, against
    the registered test run's `shared_ttt` and `shared`, the second read (W = 100) and the
    additive baseline, with wins counted both with 1% ties and strictly. That script was
    checked only on the validation runs (`--check-on-val`), where it reproduces
    `compare_round2.py`; it has not read any test predictions. These pairs were scored
    twice before, so the result is exploratory whatever it shows, and no setting is chosen
    from it.
  - **Third read: result on the 26 test doubles (read once, 2026-12-07, exploratory)**
    (`results/ttt/test_v2_round2/comparison_W10000.md`). W = 10000 lowers TTT's test error
    as it did on validation: median wMSE 0.00909, against 0.01059 at W = 100, 0.01078 for
    the registered `shared_ttt` and 0.01276 for the shared adapter. It beats W = 100 by a
    paired median of 0.00060 (interval [0.00019, 0.00097], 18 / 4 / 4; strictly lower on 20
    of 26), the registered `shared_ttt` by 0.00136 (interval [0.00025, 0.00215],
    20 / 4 / 2; 22 of 26) and the shared adapter by 0.00234 (interval [0.00122, 0.00327],
    23 / 2 / 1; 25 of 26). The additive baseline (0.00679) still beats it, by a paired
    median of 0.00402 (interval [0.00128, 0.01233]), on 19 of 26 pairs (19 / 1 / 6 with
    ties). The test doubles have now been scored three times, so this agrees with the
    validation ordering but is not a clean held-out result.
