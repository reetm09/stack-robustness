# Can STACK compose two perturbations in context? Results report (Experiment 2)

*Reet Mishra · 2026-12-11 · results fingerprint `649186ea852b`*

**Question.** STACK is an in-context model: it takes *prompt* cells and *query* cells and
generates the query cells as they would look in the prompt's condition. We ask whether this
mechanism can **compose** perturbations. Given cells with gene A perturbed (prompt) and cells with
gene B perturbed (query), does STACK predict the A+B double perturbation? We also ask whether a
small amount of fine-tuning on double perturbations teaches it to.

**Short answer: no, not in this setting.** Frozen STACK mostly returns the query unchanged: it
carries about 0% of the prompt gene's effect, where the measured doubles carry about 86%. It is 4×
worse than simply adding the two measured single-gene effects. Fine-tuning improves it by 30% but
leaves it 2.5× worse than adding. Even STACK's own single-gene predictions are about a third the
size of the measured effects and point the wrong way, so a sum of STACK's singles is no better than
predicting no change.

---

## Setup in one paragraph

- **Data:** Norman et al. 2019 (CRISPRa, K562): 105 single-gene perturbations and 131
  two-gene combinations.
- **Model:** Stack-Large-Aligned. For a pair A+B, gene A's cells are the prompt and B's cells the
  query ("A→B"); we also run the swapped order and average the two ("mean of orders").
- **Output:** the main output is "diff": the observed query profile, plus generation with the
  prompt, minus generation with a control prompt. It was fixed before any result was seen.
- **Grading:** median over pairs of wMSE (squared error weighted toward each pair's most-changed
  genes), on 2,000 highly variable genes. Truth is half of each pair's cells; the other half gives
  the noise ceiling (the *technical duplicate*).
- **Splits:**
  - **S-all:** all 131 pairs, nothing trained on pairs.
  - **S-gene:** 5 seeds; about 11 genes per seed are hidden from every training pair. The 238 test
    pairs are grouped by how many of their two genes appear in training pairs (seen 2/2,
    unseen 1/2, unseen 2/2).
- **Fine-tuning:** LoRA on every cross-cell attention layer, 2,000 steps on each seed's 82–86
  training pairs, in both orders. Settings were chosen on a validation split before the test set
  was opened.
- **Baselines** use the measured single-gene effects δ_A, δ_B:
  - *additive*: δ_A + δ_B;
  - *weighted*: w_A·δ_A + w_B·δ_B, weights fitted on training pairs;
  - *ridge* regression on the single effects.

---

## Figure 1: every STACK variant is worse than adding the two measured effects

![overview](figures/report_overview.png)

*Median wMSE on a log scale. Dashed line: noise ceiling (technical duplicate). Dotted line: predicting
no change. In B, small dots are the 5 seeds and the large dot is their mean. Frozen STACK on S-gene
test is the frozen S-all run scored on the same test pairs (see "Notes on the numbers").*

**Table 1: S-all, every pair, nothing trained on pairs** (median over pairs, halves grading)

| model | Pearson Δ | wMSE, all 131 pairs | wMSE, 33 non-additive pairs | residual Pearson (all) |
|---|---|---|---|---|
| Additive (δ_A + δ_B) | 0.917 | **0.0157** | 0.0501 | — |
| Weighted (fitted shrink, 0.7·A + 0.9·B) | **0.918** | 0.0161 | **0.0146** | 0.248 |
| Prompt only (δ_A) | 0.806 | 0.0522 | 0.0515 | 0.067 |
| Query only (δ_B) | 0.803 | 0.0556 | 0.0497 | 0.179 |
| Frozen STACK, A→B | 0.733 | 0.0610 | 0.0585 | 0.179 |
| Frozen STACK, B→A | 0.724 | 0.0648 | 0.0664 | 0.040 |
| Frozen STACK, mean of orders | 0.862 | 0.0515 | 0.0331 | 0.220 |
| Weighted, STACK's own singles | −0.102 | 0.1928 | 0.1478 | 0.242 |
| *Technical duplicate (ceiling)* | *0.947* | *0.0035* | *0.0025* | *0.852* |
| *No change (control)* | | *0.187* | | |

**Table 2: S-gene test, held-out genes** (mean over 5 seeds of each seed's median wMSE; 238 pairs)

| model | all | seen 2/2 (62) | unseen 1/2 (141) | unseen 2/2 (35) | non-additive (71) |
|---|---|---|---|---|---|
| Additive | 0.0168 | **0.0149** | 0.0192 | 0.0170 | 0.0466 |
| Weighted | **0.0164** | 0.0173 | **0.0167** | **0.0138** | 0.0292 |
| Ridge on single effects | 0.0239 | 0.0257 | 0.0300 | 0.0167 | **0.0230** |
| STACK embedding + ridge | 0.0370 | 0.0384 | 0.0395 | 0.0436 | 0.0349 |
| Frozen STACK, A→B ¹ | 0.0611 | | | | |
| Frozen STACK, mean of orders ¹ | 0.0480 | | | | |
| Fine-tuned STACK, A→B (pre-registered output) | 0.0425 | 0.0525 | 0.0413 | 0.0364 | 0.0563 |
| Fine-tuned STACK, B→A | 0.0429 | 0.0495 | 0.0508 | 0.0313 | 0.0443 |
| Fine-tuned STACK, mean of orders | 0.0334 | 0.0452 | 0.0334 | 0.0183 | 0.0236 |
| *Technical duplicate (ceiling)* | *0.0030* | *0.0036* | *0.0028* | *0.0031* | *0.0022* |

¹ Not in the auto-generated tables: the frozen S-all predictions scored on each seed's test pairs
(`results/compositional/report/sgene_test_per_seed_wmse.csv`). Only the "all" column was computed.

**Reading.** The sum of the two measured effects is about 5× the noise ceiling, and nothing built
on STACK reaches it.
- On S-all, frozen STACK (0.061) is worse than copying either single gene's effect (0.052,
  0.056).
- On held-out genes, fine-tuned STACK (0.0425) is worse than ridge and than a ridge read-out of
  STACK's own embeddings (0.0370).
- The only STACK rows that come near the sum are order averages on the non-additive pairs and on
  unseen 2/2. Figure 6 explains them.

---

## Figure 2: STACK keeps the query and barely uses the prompt (the core ICL result)

![behavior](figures/report_icl_behavior.png)

*For each pair and order we fit prediction ≈ β_prompt·δ_prompt + β_query·δ_query by least squares
on the pair's 200 most-changed genes. (β_prompt, β_query) = (1, 1) is the sum; (0, 1) is "return
the query". Grey dots are the measured doubles fitted the same way. S-gene test pairs, both orders,
all 5 seeds (476 pair-orders).*

**Table 3: what each prediction is made of** (medians over the 476 pair-orders;
`report/sgene_test_behavior_medians.csv`)

| | β_prompt | β_query | R² of the fit |
|---|---|---|---|
| Measured double | 0.86 | 0.86 | 0.91 |
| Frozen STACK | −0.04 | 1.00 | 0.94 |
| Fine-tuned STACK | 0.16 | 1.02 | 0.94 |

**Reading.**
- Measured doubles carry most of *both* genes' effects, slightly shrunk (0.86, 0.86). That is
  why adding works and shrunk adding works a little better.
- Frozen STACK's prediction is the query's own effect, almost exactly (β_query = 1.00), with
  **none** of the prompt's (β_prompt = −0.04). The fit explains 94% of its prediction, so this is
  not noise: frozen STACK reliably returns the query.
- The same holds on S-all (main figure, `figures/composition_main.png`, panel B).
- Fine-tuning moves β_prompt from 0 to 0.16: STACK learned to let in a sixth of the prompt's effect,
  far from the 0.86 the data needs.

---

## Figure 3: STACK's own single-gene predictions are too small and point the wrong way

![singles](figures/report_stack_singles.png)

*For each of the 105 single genes: STACK's predicted effect with that gene's cells as the prompt
and control cells as the query (diff − query = generation with prompt − generation with control
prompt), against the measured effect. A: effect size (L2 norm). B: Pearson r between the two
effect vectors. 2,000 highly variable genes.*

**Reading.** This is the simplest in-context task, "apply gene X's effect to control cells", and
STACK does not do it here.
- Its predicted effects are a third of the measured size (median ratio 0.34).
- Its predicted pattern is unrelated to the measured one or slightly opposite: median r = −0.10,
  and r < 0 for 75% of genes.
- So `weighted` built on STACK's singles ("Weighted, STACK's own singles" in Table 1) is fitted to
  the smallest weights allowed and scores 0.193, the same as predicting no change (0.187).
- Frozen STACK's double predictions (0.061) do better than its singles would allow because they
  keep the *measured* query (Figure 2), not because STACK models either gene's effect.

---

## Figure 4: fine-tuning helps, then levels off far above the additive baseline

![finetuning](figures/report_finetuning.png)

*A: validation wMSE (mean of the two orders) during fine-tuning, per seed (thin lines) and averaged
(thick). Step 0 is frozen STACK. B: test wMSE per seed, frozen vs fine-tuned STACK on the same
pairs. Teal band: additive baseline across seeds.*

**Reading.**
- On validation, wMSE falls from 0.058 to 0.039 by step 1,500 and is flat by 2,000. The larger
  LoRA scope is better than the final block alone (0.047).
- By step 500, the first checkpoint, it is below "query only" (0.050 vs 0.051), so it learns to do better than
  returning the query. It never gets near additive (0.013).
- On test, every seed improves, by 30% on average in both outputs (A→B 0.061 → 0.043; mean of
  orders 0.048 → 0.033). The gap to additive stays 2.5× (2× for the order mean).
- The fine-tuned A→B wMSE varies across seeds (0.033–0.056), but no seed comes near additive.

---

## Figure 5: fine-tuning does not transfer gene knowledge; it is worst on seen genes

![main](figures/composition_main.png)

*Panel D (bottom right): S-gene test by category, all 5 seeds. Panels A–C repeat the S-all results
with per-pair spread.*

**Reading.** If fine-tuning had taught STACK how particular genes combine, it would help most on
**seen 2/2** pairs, where both genes appeared in training pairs. The opposite happens.
- Fine-tuned STACK is worst there (0.0525, 3.5× additive, residual Pearson ≈ 0) and best on
  **unseen 2/2** (order mean 0.0183, within 8% of additive).
- This looks like a learned *generic* behavior, not gene-specific composition. With known genes the
  model reproduces what it saw for those genes in other pairs, which does not transfer to the new
  partner. One reading: with unknown genes it falls back on a "blend the two" behavior that
  resembles shrunk addition. This is a hypothesis; the categories have 7–28 pairs per seed.
- The STACK embedding read-out shows the opposite trend (seen 0.038 → unseen 2/2 0.044), as a
  per-gene map would.

---

## Figure 6: STACK's "wins" on non-additive pairs are the shrinkage of averaging

![halfsum](figures/composition_halfsum.png)

*S-all. Half-sum = (δ_A + δ_B)/2, a fixed shrink with no model.*

**Table 4: frozen STACK's order mean against a plain half-sum** (S-all, median wMSE by additivity group)

| group (pairs) | additive | half-sum | frozen STACK, mean of orders | weighted |
|---|---|---|---|---|
| additive pairs (98) | **0.0115** | 0.0504 | 0.0549 | 0.0162 |
| buffering/synergy (23) | 0.0517 | 0.0299 | 0.0442 | **0.0245** |
| interaction (10) | 0.0201 | 0.0124 | 0.0130 | **0.0102** |
| *all non-additive (33)* | *0.0501* | *0.0276* | *0.0331* | ***0.0146*** |
| *all pairs (131)* | ***0.0157*** | *0.0453* | *0.0515* | *0.0161* |

**Reading.**
- Averaging two predictions that each carry mostly one gene's effect gives roughly half the sum.
  On pairs whose real effect is weaker than the sum (most non-additive pairs here), that looks like
  modeling the interaction.
- A plain half-sum does as well or better than STACK's order mean in every group, including the
  10 interaction pairs (0.0124 vs 0.0130). Pair by pair, STACK's order mean beats the half-sum on
  only 12% of the 131 pairs.
- Fine-tuned STACK's order mean halving the sum's error on S-gene's non-additive pairs (0.0236 vs
  0.0466, Table 2) should be read the same way.
- Residual Pearson, which asks "did it predict the non-additive part?", rewards any prediction
  smaller than the sum on these pairs. The query-only reference scores 0.83 on buffering pairs. It
  is not evidence of learned interactions.

---

## Three takeaways

1. **Frozen STACK does not compose in context; it preserves the query.** Its prediction for A+B is
   B's measured effect plus almost none of A's (β_prompt ≈ 0, β_query ≈ 1; Figure 2). It is 4× worse
   than adding the two measured effects and no better than copying one (0.061 vs 0.016; Table 1).
   Asked to apply a single gene's effect to control cells, it predicts a third of the size in an
   unrelated or opposite direction (r = −0.10; Figure 3).

2. **Light fine-tuning teaches the format, not composition.** LoRA fine-tuning on 82–86 pairs
   improves frozen STACK by 30% on the same held-out pairs, but stays 2.5× worse than adding
   (0.0425 vs 0.0168) and worse than a ridge on STACK's embeddings (Figure 4, Table 2). It raises
   the prompt's share only to 0.16, and it is worst on pairs whose genes it trained on (Figure 5),
   so it learned a generic adjustment, not how genes combine.

3. **Adding the measured effects is the bar, and STACK's apparent interaction wins are shrinkage.**
   No STACK variant beats δ_A + δ_B on any split; a fitted global shrink (`weighted`) matches or
   beats it. Where STACK looks good (non-additive pairs, unseen 2/2), it is the average of two
   orders. A model-free half-sum does as well (Figure 6), and residual Pearson rewards smaller
   predictions on these pairs.

## What this says about STACK as an in-context model for composition

- **The in-context channel carries the cell state, not the perturbation.** Composition needs an
  operator "apply the prompt's perturbation to the query". In our use, frozen STACK acts as
  "keep the query's state, take little from the prompt". The subtraction in "diff" (prompt vs
  control prompt) isolates exactly the prompt-specific signal, and that signal is small and does
  not match the prompt gene's measured effect, even when the query is control cells. So the failure
  is not specific to doubles. The perturbation-transfer step that composition builds on is missing.
- **The information is partly in the representation but the generator doesn't use it.** A linear
  read-out of STACK's frozen embeddings (embedding + ridge, 0.037) beats STACK's own generation
  (0.061 frozen, 0.043 fine-tuned). But it is still 2.2× worse than adding the measured effects. The
  embeddings keep some perturbation information and lose more than the measured single-gene
  profiles already provide.
- **Format can be taught cheaply; composition was not, at this scale.** A few hundred LoRA steps
  get STACK below "return the query" on validation, so the model can adapt to a new prompt/query
  convention. 2,000 steps on about 85 pairs did not get it to even the additive behavior
  (β ≈ (0.86, 0.86)), the simple structure most of these doubles follow.
- **What would be needed.** Plausible routes, none tested here:
  - train STACK to predict the residual over δ_A + δ_B rather than the full double;
  - give it many more combinations;
  - design prompts where the in-context signal is the effect itself rather than a cell state.
  For practical prediction of unseen doubles in this dataset, a shrunk sum of measured single
  effects is the method to use.

## Notes on the numbers (limits of these conclusions)

- **One dataset, one checkpoint, one output convention:** Norman 2019 CRISPRa in K562,
  Stack-Large-Aligned, "diff". The raw output is worse still (S-all 0.47). Other cell systems,
  perturbation types or checkpoints may differ.
- **Small fine-tuning grid:** 2 LoRA scopes × up to 2,000 steps, one learning rate, following the
  team's Study 1 recipe. Validation was still flattening, not rising, at step 2,000, which is the
  edge of the grid; longer training might help a little. Q5, an order-consistency loss term, was
  dropped before testing.
- **Frozen STACK on S-gene test** (Table 2 footnote, Figures 1B and 4B) is the S-all frozen run
  scored on each seed's test pairs with the same scoring code. That code reproduces the S-all table
  value exactly (0.0610). Frozen STACK never trains, so the comparison is fair. These rows are not
  in `scores.csv`.
- **Small groups:** S-all has 10 interaction pairs; S-gene's unseen 2/2 has 35 pairs over 5 seeds.
- **Fine-tuned seeds vary:** test wMSE 0.033–0.056. Seeds 2 and 3, run last, moved the mean from
  0.0370 (3 seeds) to 0.0425.

## Reproduce

```bash
cd stack-robustness
python compositional/scripts/make_table.py      # LaTeX tables (+ EVALUATION.md) (fingerprint 649186ea852b)
python compositional/scripts/plot_report.py     # figures/report_*.png + results/compositional/report/*.csv
python compositional/scripts/plot_main.py       # figures/composition_main.png
python compositional/scripts/plot_extra.py      # figures/composition_halfsum.png (+ 2 more)
```
