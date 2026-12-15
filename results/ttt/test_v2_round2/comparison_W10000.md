# Third read: TTT with both round-2 changes at W = 10000 on the test doubles

Median wmse on `stack_genes` (lower is better), T = 1, diff-scored. PROTOCOL.md, "Third read of the test pairs", fixes how these are read; the test doubles were scored twice before, so this is exploratory.

| run | pairs | median |
|---|---|---|
| additive | 26 | 0.00679 |
| shared | 26 | 0.01276 |
| shared_ttt | 26 | 0.01078 |
| W = 100 | 26 | 0.01059 |
| W = 10000 | 26 | 0.00909 |

## Paired differences

B minus A per pair, so positive means A is better; bootstrap 95% interval for the median (10,000 resamples); ties are differences within 1% of B's value; strict wins count every pair where A's wMSE is lower.

| A vs B | pairs | median | 95% interval | A better / tie / B better | A lower (strict) |
|---|---|---|---|---|---|
| W = 10000 vs shared_ttt | 26 | +0.00136 | [+0.00025, +0.00215] | 20 / 4 / 2 | 22 of 26 |
| W = 10000 vs W = 100 | 26 | +0.00060 | [+0.00019, +0.00097] | 18 / 4 / 4 | 20 of 26 |
| W = 10000 vs shared | 26 | +0.00234 | [+0.00122, +0.00327] | 23 / 2 / 1 | 25 of 26 |
| W = 10000 vs additive | 26 | -0.00402 | [-0.01233, -0.00128] | 6 / 1 / 19 | 7 of 26 |
| W = 100 vs shared_ttt | 26 | +0.00071 | [+0.00003, +0.00118] | 17 / 2 / 7 | 18 of 26 |
