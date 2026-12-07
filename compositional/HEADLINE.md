# Experiment 2: headlines and interpretation

> Hand-written companion to [`EVALUATION.md`](EVALUATION.md). It has the same sections and
> tables, and each table gets an interpretation and one headline.
> - results fingerprint: `31bb3e945612` · written 2026-12-07 from my runs: the CPU baselines
>   (step 5, 2026-12-06) and frozen STACK on GPU2 (steps 6–7, 2026-12-07).
> - STACK rows: frozen STACK on S-all and S-shared ("diff" output, fixed in advance; both prompt
>   orders). Fine-tuned STACK (S-gene) is still running, so sections 2–3 are about the simple
>   methods only.
> - The previous version (fingerprint `e07a5296e6dd`, before STACK) is kept in
>   `results/compositional/archive/e07a5296e6dd/`.
> - `scripts/make_table.py` warns when the results change; rewrite this file when it does.

## Summary headline

**Frozen STACK does not combine two perturbations well.** On all 131 pairs it is about 4× worse
than simply adding the two single-gene effects (median wMSE 0.061 vs 0.016), and no better than
copying one gene's effect (0.052–0.056).
- Averaging its two prompt orders helps (0.052). On the pairs that don't add up, that average
  beats the plain sum (non-additive −34%, interaction −35%).
- It still trails the simple shrunk sum (`weighted`). The average probably wins for the same reason
  `weighted` does: averaging two predictions that each carry mostly one gene's effect gives
  something smaller than the sum. The behavior fits (`behavior.csv`) can test this.
- The adding baseline (about 5× the noise ceiling, 0.016 vs 0.003) stays the bar to beat;
  fine-tuning (S-gene) is under way.

Before STACK, the picture was: the plain sum is strong for most pairs; shrinking it (`weighted`)
cuts the error by 71% on S-all's non-additive pairs, and ridge by 51% on S-gene's, but the same
shrinkage hurts the pairs that do add up.

## All headlines

**1 · S-all** (Q1–Q3, all 131 pairs, nothing trained on pairs) — [section](#1-s-all)
- **1a all pairs:** frozen STACK (A→B) is 4× worse than the plain sum (0.061 vs 0.0157) and worse
  than either one-gene reference. Averaging both orders gives 0.0515. A global shrink (`weighted`)
  ties the plain sum (0.0161).
- **1a non-additive:** averaging STACK's two orders cuts the sum's error by 34% (0.0501 → 0.0331)
  and has the best residual Pearson (0.79), but shrinking the sum is still better (0.0146, −71%).
- **1a additive:** on pairs that add up, STACK is 5× worse than the sum (0.0637 vs 0.0115);
  shrinking makes the sum 40% worse.
- **1a buffering/synergy:** the sum is most wrong here (0.052); the STACK average (0.044) lies
  between the sum and `weighted` (0.025).
- **1a interaction:** on the 10 interaction pairs, the STACK average comes close to `weighted`
  (0.0130 vs 0.0102; the sum is 0.0201). It has the lowest MSE and the best residual Pearson
  (0.66). Ten pairs, so indicative only.
- **1a order:** the two orders give similar wMSE (0.061 vs 0.065), but residual Pearson falls from
  0.18 (A→B) to 0.04 (B→A). A→B's 0.179 equals the query-only reference exactly, which suggests
  frozen STACK mostly keeps the query and adds little of the prompt.
- **1a raw output:** STACK's raw generated cells are far off (0.47, worse than predicting control,
  0.19). Its prompt-independent shift must be removed ("diff") before STACK is usable at all.
- **1b (all cells):** grading on all cells leaves every S-all ranking unchanged, STACK included
  (A→B 0.0618, average 0.0507).

**2 · S-gene test** (Q4–Q5, held-out genes) — [section](#2-s-gene-test)
- **2a all test pairs:** no simple method beats the plain sum on new genes; ridge is 42% worse.
- **2a seen 2/2:** when both genes were seen in training, the plain sum is clearly best, and both
  fitted methods are worse.
- **2a unseen 1/2:** `weighted` helps a little (−13%), but ridge breaks down (0.030, +56%).
- **2a unseen 2/2:** the hardest category is where the fitted methods do best (`weighted` −19%).
- **2a non-additive:** on pairs that don't add up, ridge halves the sum's error even for new
  genes.
- **2b (all cells):** grading on all cells leaves every S-gene ranking unchanged.

**3 · S-gene validation** (settings only, not results) — [section](#3-s-gene-validation)
- **3a all:** ridge is worst everywhere on validation (2.4× the sum's error). That is a warning for
  any method fitted on this many pairs.
- **3a seen 2/2:** ridge's worst case (0.044) is on pairs whose genes it saw.
- **3a unseen 1/2:** `weighted` and the plain sum tie exactly (0.0168).
- **3a unseen 2/2:** `weighted` is best (0.0087), the same direction as on test.

**4 · S-shared** (team comparison, 26 pairs) — [section](#4-s-shared)
- **4a all:** on the team's split, ridge is best (0.0135); on our harder splits it is not. Frozen
  STACK (A→B, 0.082) is 5–6× worse than ridge and the sum; the order average gives 0.052. Here
  B→A (0.054) beats A→B, the opposite of S-all, so which order wins depends on the pairs.
- **4a non-additive:** with only 6 non-additive pairs, ridge leads (0.016) and the STACK average is
  about 3× worse (0.051), but this is too few to conclude anything.
- **4b (all cells):** grading on all cells leaves the S-shared rankings unchanged.

**5 · Appendix, full STACK gene panel** — [section](#5-appendix)
- **5a S-all:** on all genes the errors shrink and models look more alike, but the conclusions
  hold. Frozen STACK still trails the sum (0.024 vs 0.007); on non-additive pairs the STACK average
  ties it (0.0163 vs 0.0158).
- **5b S-gene test:** on all genes `weighted` edges ahead of the plain sum, and ridge stays worst
  overall but best on non-additive pairs.
- **5c S-gene validation:** the same as the main panel: ridge is about 2× worse.
- **5d S-shared:** ridge is best on the team split on all genes too; frozen STACK stays 3–4× worse.

---

## How to read this file

- **Numbers:** medians over pairs of wMSE, the main error measure (lower is better), plus
  Pearson and residual Pearson where useful. For S-gene they are the mean over the 5 seeds.
  "−71%" means 71% lower error than the plain sum. Full tables are in EVALUATION.md, under the
  same section numbers.
- **Ceiling vs floor:**
  - the technical duplicate (the other half of the real cells) is the best achievable score, the
    noise ceiling;
  - "nothing changes" (control) is the floor.
- **A caveat on residual Pearson**, which asks "did it predict the part that is *not* the sum?":
  - on buffering pairs, the leftover is mostly "the sum, shrunk";
  - so any prediction that moves genes *less* than the sum scores high, even the one-gene-only
    references (0.71 and 0.83 on S-all buffering pairs);
  - so a high residual Pearson does not by itself mean a model understood an interaction;
  - always compare it with the prompt-only and query-only rows.
- **STACK rows:**
  - "A→B" is the pair as listed: A's cells are the prompt, B's cells are the query that STACK
    transforms; "B→A" swaps them;
  - "mean of both orders" averages the two predictions;
  - all are the "diff" output (query + generated with prompt − generated with a control prompt),
    fixed in advance as the main output; "raw" is the generated cells as they are.
- **Averaging is a kind of shrinking.** If each order mostly carries one gene's effect, their
  average is smaller than the sum. So the order average can win on buffering pairs for the same
  reason `weighted` does, without STACK having learned the interaction.

---

<a id="1-s-all"></a>

# 1. S-all — every pair, nothing trained (Q1–Q3)

| about this split | |
|---|---|
| pairs graded | all 131 doubles |
| training pairs | none; only `weighted`'s two weights are fitted, each fold's on the other 4 folds (it chose w = (0.7, 0.9) in every fold) |
| not applicable | ridge and fine-tuned STACK |
| frozen STACK | my run on GPU2, 2026-12-07 (`s_all.sh`; Stack-Large-Aligned); infer half of the single-gene cells; median of 2 draws |

## 1a. S-all, graded against half of the cells (main)

### 1a. S-all · All held-out pairs (131 pairs), halves
**Key numbers (wMSE):**

| prediction | wMSE |
|---|---|
| additive | 0.0157 |
| weighted | 0.0161 |
| prompt only | 0.0522 |
| query only | 0.0556 |
| STACK frozen (A→B) | 0.0610 |
| STACK frozen (B→A) | 0.0648 |
| STACK, mean of both orders | 0.0515 |
| STACK frozen, raw output (A→B) | 0.4695 |
| duplicate (ceiling) | 0.0035 |

**Interpretation:**
- The plain sum is already good: about 4.5× the noise ceiling, and about 3× better than using only
  one gene's effect. So a model that "copies the prompt" or "keeps the query" would be clearly
  worse than adding.
- **Frozen STACK is that kind of model.** In either order it is worse than both one-gene references
  (0.061 and 0.065 vs 0.052 and 0.056), so it does not combine the two effects.
- Its residual Pearson in the A→B order (0.179) equals the query-only reference exactly, and in
  the B→A order it is near zero (0.04). STACK mostly keeps the query's own change and adds little of
  the prompt's. `behavior.csv` (β_prompt, β_query per pair) can confirm this per pair.
- Averaging the two orders helps (0.0515, Pearson 0.86), roughly matching the prompt-only
  reference, but it is still 3× worse than the sum.
- Raw generated cells (0.47) are worse than predicting control (0.19): without the "diff"
  correction, STACK's output is dominated by a shift that does not depend on the prompt.
- `weighted` (0.7·A + 0.9·B) ties the sum in the median. Its Pearson is the same (0.918 vs 0.917),
  because shrinking barely changes the pattern of changes, only their size.
- Its residual Pearson (0.25) is only modestly above the query-only reference (0.18).

**Headline:** frozen STACK is 4× worse than adding the two effects and no better than copying one;
a global shrink ties the plain sum (its gains and losses cancel, next three tables).

### 1a. S-all · Non-additive pairs (33 pairs), halves
**Key numbers (wMSE):**

| prediction | wMSE |
|---|---|
| additive | 0.0501 |
| weighted | 0.0146 |
| prompt only | 0.0515 |
| query only | 0.0497 |
| STACK frozen (A→B) | 0.0585 |
| STACK frozen (B→A) | 0.0664 |
| STACK, mean of both orders | 0.0331 |
| duplicate | 0.0025 |

**Interpretation:**
- On the pairs where the sum is known to fit badly, the sum is no better than using one gene alone
  (all about 0.05).
- Shrinking the sum cuts the error by 71%. Most "non-additive" pairs are mainly *weaker* than the
  sum (buffering), not doing something entirely new.
- `weighted` is still about 6× the noise ceiling.
- Frozen STACK in one order is no better than the sum (0.059 and 0.066). The order average beats
  the sum by 34% (0.0331), with the lowest MSE (0.0019) and the best residual Pearson (0.79), but
  `weighted` is still twice as good. See the averaging caveat in "How to read this file".

**Headline:** shrinking the sum cuts the error by 71% on pairs that don't add up; the STACK order
average cuts it by 34%.

### 1a. S-all · Additive pairs (98 pairs), halves
**Key numbers (wMSE):** additive 0.0115 · weighted 0.0162 · STACK A→B 0.0637 · STACK B→A 0.0639 ·
STACK mean of both orders 0.0549 · duplicate 0.0037.

**Interpretation:**
- For pairs that add up, the plain sum is about 3× the noise ceiling, and shrinking it makes it 40%
  worse.
- Together with the previous table, this is the trade-off a single global weight faces: it can't
  help non-additive pairs without hurting additive ones.
- Frozen STACK is 5× worse than the sum here, and averaging its orders barely helps (0.055). On the
  pairs where adding is right, STACK's predictions are simply too far from the sum.

**Headline:** on pairs that add up, the plain sum is best; shrinking makes it 40% worse, and frozen
STACK is 5× worse.

### 1a. S-all · Buffering/synergy pairs (23 pairs), halves
**Key numbers:**

| prediction | wMSE | residual Pearson |
|---|---|---|
| additive | 0.0517 | — |
| weighted | 0.0245 | 0.86 |
| prompt only | 0.0522 | 0.71 |
| query only | 0.0556 | 0.83 |
| STACK frozen (A→B) | 0.0610 | 0.81 |
| STACK frozen (B→A) | 0.0700 | 0.62 |
| STACK, mean of both orders | 0.0442 | 0.81 |
| duplicate | 0.0029 | — |

**Interpretation:**
- This is the group where the plain sum is most wrong.
- Shrinking halves the error, but it stays 8× above the ceiling, because one global weight can't
  match each pair's own dampening (each pair has its own c₁, c₂).
- The residual Pearsons are all high, including for the one-gene references. That's the caveat
  above: here, residual Pearson rewards anything smaller than the sum.
- The STACK order average (0.044) is between the sum and `weighted`; its high residual Pearson
  (0.81) is no higher than the query-only reference's (0.83), so it is not evidence of an
  understood interaction.

**Headline:** these 23 pairs are where the sum is most wrong (0.052); shrinking halves that error,
and the STACK order average recovers less than half as much (0.044).

### 1a. S-all · Interaction pairs (10 pairs), halves
**Key numbers:**

| prediction | wMSE | Pearson |
|---|---|---|
| additive | 0.0201 | 0.85 |
| weighted | 0.0102 | — |
| query only | 0.0389 | — |
| prompt only | 0.0472 | 0.66 |
| STACK frozen (A→B) | 0.0401 | 0.56 |
| STACK frozen (B→A) | 0.0510 | 0.61 |
| STACK, mean of both orders | 0.0130 | 0.82 |
| duplicate | 0.0019 | — |

**Interpretation:**
- The sum's wMSE here is *lower* than on buffering pairs. "Interaction" was defined relative to each
  pair's own noise level, not by raw error, so these pairs are not "the worst" in absolute terms.
- Shrinking still halves the error. The residual Pearson for `weighted` (0.59) is above the one-gene
  references (0.08 and 0.46), so part of the non-sum signal is caught.
- The STACK order average does well here: 0.0130 (−35% vs the sum, close to `weighted`'s 0.0102),
  the lowest MSE (0.0012) and the best residual Pearson (0.66, above both one-gene references,
  0.08 and 0.46). Each order alone is worse than the sum (0.040, 0.051).
- Only 10 pairs, so treat this as indicative.

**Headline:** on the 10 interaction pairs, shrinking halves the error and the STACK order average
comes close to it (0.013 vs 0.010); every method stays about 5× above the noise floor.

## 1b. S-all, graded against all cells (robustness)

### 1b. S-all · All held-out pairs (131 pairs), all cells
**Key numbers (wMSE):** additive 0.0150 · weighted 0.0152 · prompt only 0.0552 · query only
0.0573 · STACK A→B 0.0618 · STACK B→A 0.0641 · STACK mean of both orders 0.0507.

**Interpretation:** same order as in halves mode, and the values shift by under 0.001. The
duplicate can't exist here ("n/a").

**Headline:** grading on all cells doesn't change the S-all picture, STACK included.

### 1b. S-all · Non-additive pairs (33 pairs), all cells
**Key numbers (wMSE):** additive 0.0439 · weighted 0.0146 · prompt only 0.0569 · query only
0.0515 · STACK A→B 0.0605 · STACK B→A 0.0641 · STACK mean of both orders 0.0313.

**Interpretation:** the gain from shrinking holds (about two-thirds lower error). The sum's error drops a little with less
noise in the truth (−0.006).

**Headline:** the shrinkage gain on non-additive pairs holds on all cells.

### 1b. S-all · Additive pairs (98 pairs), all cells
**Key numbers (wMSE):** additive 0.0116 · weighted 0.0153 · STACK A→B 0.0660 · STACK mean of both
orders 0.0560.

**Interpretation:** the cost of shrinking additive pairs is the same as in halves mode.

**Headline:** the plain sum stays best on additive pairs on all cells.

### 1b. S-all · Buffering/synergy pairs (23 pairs), all cells
**Key numbers (wMSE):** additive 0.0483 · weighted 0.0210 · the one-gene references about 0.057 ·
STACK A→B 0.0617 · STACK mean of both orders 0.0412.

**Interpretation:** unchanged ranking. Shrinking still roughly halves the error.

**Headline:** the buffering result is unchanged on all cells.

### 1b. S-all · Interaction pairs (10 pairs), all cells
**Key numbers (wMSE):** additive 0.0213 · weighted 0.0106 · query only 0.0397 · prompt only 0.0537 ·
STACK A→B 0.0409 · STACK mean of both orders 0.0132.

**Interpretation:** unchanged ranking, still only 10 pairs.

**Headline:** the interaction result is unchanged on all cells.

**Section 1b headline:** grading on all cells leaves every S-all ranking unchanged, STACK included.

---

<a id="2-s-gene-test"></a>

# 2. S-gene test — held-out genes (Q4–Q5)

| about this split | |
|---|---|
| pairs graded | 238 test pairs over 5 seeds (about 11 hidden genes per seed) |
| training pairs | every pair without a hidden gene (82–86 per seed); `weighted` and ridge are fitted on these |
| categories | seen 2/2 · unseen 1/2 · unseen 2/2 |
| values | mean over seeds of each seed's median |

## 2a. S-gene test, graded against half of the cells (main)

### 2a. S-gene test · all test pairs (238 pairs, 5 seeds), halves
**Key numbers (wMSE):** additive 0.0168 · weighted 0.0164 · ridge 0.0239 · duplicate 0.0030.

**Interpretation:**
- With training pairs available, `weighted` again only ties the plain sum (−2%).
- Ridge, which learns a separate adjustment for every gene, is 42% *worse*. Its per-gene
  adjustments, learned on other pairs, don't transfer well to pairs involving genes it never saw in
  a pair.
- Its chosen penalty strength varied a lot across seeds (λ from 3 to 100 on test, 0.01 to 316 on validation; `fit_info.json`),
  another sign of instability.

**Headline:** no simple method beats the plain sum on new genes, and ridge is 42% worse.

### 2a. S-gene test · category seen 2/2 (62 pairs, 5 seeds), halves
**Key numbers:**

| prediction | wMSE | residual Pearson |
|---|---|---|
| additive | 0.0149 | — |
| weighted | 0.0173 | −0.10 |
| ridge | 0.0257 | 0.12 |

**Interpretation:**
- Surprisingly, the easiest category is where both fitted methods do worst relative to the sum.
- The negative residual Pearson for `weighted` means its shrinkage points the *wrong way* for these
  pairs: their real leftovers are, if anything, in the direction of a bigger effect than the sum.
- This may be chance in which pairs land in this category (62 pairs over 5 seeds). It's worth
  checking per seed later.

**Headline:** when both genes were seen in training, the plain sum is clearly best, and both
fitted methods are worse.

### 2a. S-gene test · category unseen 1/2 (141 pairs, 5 seeds), halves
**Key numbers (wMSE):** additive 0.0192 · weighted 0.0167 · ridge 0.0300.

**Interpretation:**
- This is the biggest category (about 60% of test pairs).
- `weighted` helps (−13%). Ridge is 56% worse, which accounts for most of its poor overall
  number.

**Headline:** `weighted` helps a little on pairs with one new gene, but ridge breaks down (+56%).

### 2a. S-gene test · category unseen 2/2 (35 pairs, 5 seeds), halves
**Key numbers:**

| prediction | wMSE | residual Pearson |
|---|---|---|
| additive | 0.0170 | — |
| weighted | 0.0138 | 0.42 |
| ridge | 0.0167 | 0.39 |

**Interpretation:**
- Against expectation, the hardest category (neither gene seen in a training pair) is where the
  fitted methods look best: `weighted` −19%, ridge level with the sum.
- These methods only use the single-gene effects plus a learned shrink, so "unseen" genes don't
  hurt them the way they would hurt a model that memorises genes.
- 35 pairs in total, about 7 per seed.

**Headline:** the hardest category is where the fitted methods do best (`weighted` −19%).

### 2a. S-gene test · non-additive pairs (71 pairs, 5 seeds), halves
**Key numbers (wMSE):** additive 0.0466 · weighted 0.0292 · ridge 0.0230 · duplicate 0.0022.

**Interpretation:**
- On the pairs that don't add up, both fitted methods help a lot: `weighted` −37%, ridge −51%.
- Ridge's per-gene flexibility pays off exactly where the sum is wrong, and costs it where the sum
  is right. It's still 10× above the noise ceiling.

**Headline:** on pairs that don't add up, ridge halves the sum's error even for new genes.

## 2b. S-gene test, graded against all cells (robustness)

### 2b. S-gene test · all test pairs (238 pairs, 5 seeds), all cells
**Key numbers (wMSE):** additive 0.0157 · weighted 0.0156 · ridge 0.0254.

**Interpretation:** the same order as in halves mode.

**Headline:** the overall S-gene ranking is unchanged on all cells.

### 2b. S-gene test · category seen 2/2 (62 pairs, 5 seeds), all cells
**Key numbers (wMSE):** additive 0.0132 · weighted 0.0204 · ridge 0.0277.

**Interpretation:** the plain sum is still best. `weighted` is even further behind here
(+0.003 vs halves mode).

**Headline:** the plain sum still wins on seen 2/2 on all cells.

### 2b. S-gene test · category unseen 1/2 (141 pairs, 5 seeds), all cells
**Key numbers (wMSE):** additive 0.0176 · weighted 0.0172 · ridge 0.0308.

**Interpretation:** `weighted`'s edge shrinks to about 2%, and ridge stays far behind.

**Headline:** on unseen 1/2, ridge is still worst on all cells; `weighted` ≈ sum.

### 2b. S-gene test · category unseen 2/2 (35 pairs, 5 seeds), all cells
**Key numbers (wMSE):** additive 0.0164 · weighted 0.0122 · ridge 0.0156.

**Interpretation:** same order as halves; `weighted` is still about 25% better.

**Headline:** `weighted` still leads on unseen 2/2 on all cells.

### 2b. S-gene test · non-additive pairs (71 pairs, 5 seeds), all cells
**Key numbers (wMSE):** additive 0.0495 · weighted 0.0297 · ridge 0.0258.

**Interpretation:** the same story: ridge, then `weighted`, both well ahead of the sum.

**Headline:** the non-additive gain holds on all cells.

**Section 2b headline:** grading on all cells leaves every S-gene ranking unchanged.

---

<a id="3-s-gene-validation"></a>

# 3. S-gene validation — for choosing settings only

| about this split | |
|---|---|
| pairs graded | 156 validation pairs over 5 seeds, from inside the training pairs |
| training pairs | fewer than for test (50–54 per seed vs 82–86) |
| use | choose settings here; **these numbers are not results** |

## 3a. S-gene validation, graded against half of the cells

### 3a. S-gene validation · all validation pairs (156 pairs, 5 seeds), halves
**Key numbers (wMSE):** additive 0.0129 · weighted 0.0133 · ridge 0.0306.

**Interpretation:**
- Ridge is 2.4× worse than the sum here, more than on test.
- One plausible reason (not tested): validation fits use about a third fewer training pairs, and a
  per-gene model needs more pairs.
- This matters for step 8: fine-tuned STACK will be tuned here, with the same small number of
  training pairs.

**Headline:** ridge is worst everywhere on validation (2.4× the sum), which is a warning for any
method fitted on few pairs.

### 3a. S-gene validation · category seen 2/2 (37 pairs, 5 seeds), halves
**Key numbers (wMSE):** additive 0.0164 · weighted 0.0145 · ridge 0.0436.

**Interpretation:** unlike on test, `weighted` beats the sum here. Ridge's worst number anywhere
is on this category.

**Headline:** ridge's worst case (0.044) is on pairs whose genes it saw.

### 3a. S-gene validation · category unseen 1/2 (83 pairs, 5 seeds), halves
**Key numbers (wMSE):** additive 0.0168 · weighted 0.0168 · ridge 0.0316.

**Interpretation:** the sum and `weighted` tie, and ridge is about 2× worse.

**Headline:** `weighted` and the plain sum tie exactly (0.0168).

### 3a. S-gene validation · category unseen 2/2 (36 pairs, 5 seeds), halves
**Key numbers (wMSE):** additive 0.0101 · weighted 0.0087 · ridge 0.0231.

**Interpretation:** `weighted` is best (−14%), the same direction as on test.

**Headline:** `weighted` is best on unseen 2/2 (0.0087), as on test.

---

<a id="4-s-shared"></a>

# 4. S-shared — the team's split (reference)

| about this split | |
|---|---|
| pairs graded | 26 random test pairs (the team's pick) |
| training pairs | the other 105 doubles |
| caveat | only 6 non-additive pairs |

## 4a. S-shared, graded against half of the cells (main)

### 4a. S-shared · All held-out pairs (26 pairs), halves
**Key numbers (wMSE):** additive 0.0153 · weighted 0.0164 · ridge 0.0135 · STACK A→B 0.0821 ·
STACK B→A 0.0537 · STACK mean of both orders 0.0522 · STACK raw (A→B) 0.4591 · duplicate 0.0037.

**Interpretation:**
- These reproduce the November numbers.
- Ridge is best here (−12%). It has the most training pairs (105), and these random test pairs
  mostly involve genes already seen.
- That's a different picture from S-gene, which shows why we built the harder splits.
- Frozen STACK is 5–6× worse than ridge in the A→B order (0.082). Here B→A (0.054) is much better
  than A→B, the opposite of S-all, so neither order is reliably better. The order average (0.052)
  matches S-all's.

**Headline:** on the team's split ridge is best (0.0135), but not on our harder splits; frozen
STACK is 4–6× worse.

### 4a. S-shared · Non-additive pairs (6 pairs), halves
**Key numbers (wMSE):** additive 0.0196 · weighted 0.0198 · ridge 0.0164 · STACK A→B 0.0673 ·
STACK B→A 0.0578 · STACK mean of both orders 0.0511.

**Interpretation:** ridge is ahead and frozen STACK is about 3× worse, but with only 6 pairs a single
pair can flip the result.

**Headline:** with only 6 non-additive pairs, ridge leads, but this is too few to conclude
anything.

## 4b. S-shared, graded against all cells (robustness)

### 4b. S-shared · All held-out pairs (26 pairs), all cells
**Key numbers (wMSE):** additive 0.0151 · weighted 0.0155 · ridge 0.0122 · STACK A→B 0.0840 ·
STACK B→A 0.0602 · STACK mean of both orders 0.0534.

**Interpretation:** same order as halves mode.

**Headline:** the S-shared ranking is unchanged on all cells.

### 4b. S-shared · Non-additive pairs (6 pairs), all cells
**Key numbers (wMSE):** additive 0.0200 · weighted 0.0188 · ridge 0.0148 · STACK A→B 0.0749 ·
STACK mean of both orders 0.0534.

**Interpretation:** same order, same small-sample caveat.

**Headline:** ridge still leads on S-shared's 6 non-additive pairs on all cells.

**Section 4b headline:** grading on all cells leaves the S-shared rankings unchanged.

---

<a id="5-appendix"></a>

# 5. Appendix — full STACK gene panel (11,789 genes)

*In short:* the main tables use the 2,000 genes that vary most. Here every gene STACK predicts is
included, and most of them barely change.
- Every error drops, because thousands of near-zero genes are averaged in.
- Pearson drops too, because those genes are mostly noise.
- Even the real repeat experiment scores no better on Pearson than the plain sum on S-all
  (both 0.853).

## 5a. S-all, full STACK gene panel

### 5a. S-all · STACK genes · all held-out pairs (131 pairs), halves
**Key numbers (wMSE):** additive 0.0070 · weighted 0.0075 · one-gene references 0.0215 ·
STACK A→B 0.0240 · STACK mean of both orders 0.0199 · duplicate 0.0024.

**Interpretation:** the same order as on the main panel (sum ≈ `weighted`, one-gene references
and frozen STACK about 3× worse).

**Headline:** the S-all overall result holds on all genes.

### 5a. S-all · STACK genes · non-additive pairs (33 pairs), halves
**Key numbers (wMSE):** additive 0.0158 · weighted 0.0080 · STACK A→B 0.0234 · STACK mean of both
orders 0.0163.

**Interpretation:** shrinking halves the error, a smaller gain than the 71% on the main panel but
the same direction. On all genes the STACK order average only ties the sum (it beat it by 34% on
the main panel).

**Headline:** shrinking still halves the error on non-additive pairs on all genes.

### 5a. S-all · STACK genes · all held-out pairs (131 pairs), all cells
**Key numbers (wMSE):** additive 0.0066 · weighted 0.0065.

**Interpretation:** a tie, as before.

**Headline:** a tie between the sum and `weighted`, on all genes and all cells.

### 5a. S-all · STACK genes · non-additive pairs (33 pairs), all cells
**Key numbers (wMSE):** additive 0.0208 · weighted 0.0076.

**Interpretation:** the gain from shrinking is large again (−63%).

**Headline:** the non-additive gain holds on all genes and all cells.

## 5b. S-gene test, full STACK gene panel

### 5b. S-gene test · STACK genes · all test pairs (238 pairs, 5 seeds), halves
**Key numbers (wMSE):** additive 0.0076 · weighted 0.0070 · ridge 0.0107.

**Interpretation:** on all genes, `weighted` edges ahead of the sum (−8%), and ridge is still
worst (+41%).

**Headline:** on all genes `weighted` edges ahead of the plain sum, and ridge stays worst overall.

### 5b. S-gene test · STACK genes · non-additive pairs (71 pairs, 5 seeds), halves
**Key numbers (wMSE):** additive 0.0180 · weighted 0.0115 · ridge 0.0100.

**Interpretation:** the same as the main panel: ridge is best on the pairs that don't add up.

**Headline:** ridge is best on non-additive pairs on all genes too (−44%).

### 5b. S-gene test · STACK genes · all test pairs (238 pairs, 5 seeds), all cells
**Key numbers (wMSE):** additive 0.0073 · weighted 0.0071 · ridge 0.0112.

**Interpretation:** unchanged order.

**Headline:** the S-gene result is unchanged on all genes and all cells.

### 5b. S-gene test · STACK genes · non-additive pairs (71 pairs, 5 seeds), all cells
**Key numbers (wMSE):** additive 0.0208 · weighted 0.0127 · ridge 0.0110.

**Interpretation:** unchanged order.

**Headline:** ridge still leads on non-additive pairs on all genes and all cells.

## 5c. S-gene validation, full STACK gene panel

### 5c. S-gene validation · STACK genes · all validation pairs (156 pairs, 5 seeds), halves
**Key numbers (wMSE):** additive 0.0063 · weighted 0.0062 · ridge 0.0128.

**Interpretation:** ridge is again about 2× worse; the sum and `weighted` tie.

**Headline:** on validation, ridge is about 2× worse on all genes too.

## 5d. S-shared, full STACK gene panel

### 5d. S-shared · STACK genes · all held-out pairs (26 pairs), halves
**Key numbers (wMSE):** additive 0.0068 · weighted 0.0072 · ridge 0.0059 · STACK A→B 0.0272 ·
STACK B→A 0.0198 · STACK mean of both orders 0.0175.

**Interpretation:** ridge is best, as on the main panel.

**Headline:** ridge is best on the team split on all genes too.

### 5d. S-shared · STACK genes · all held-out pairs (26 pairs), all cells
**Key numbers (wMSE):** additive 0.0063 · weighted 0.0064 · ridge 0.0056.

**Interpretation:** unchanged order.

**Headline:** the S-shared ranking is unchanged on all genes and all cells.
