# Exploratory round 2 on the test doubles (read once)

Median wmse on `stack_genes` (lower is better), T = 1, diff-scored. PROTOCOL.md, "Exploratory test run", fixes how these are read; the test doubles were scored before, so this is exploratory.

| run | pairs | median |
|---|---|---|
| additive | 26 | 0.00679 |
| shared | 26 | 0.01276 |
| shared_ttt | 26 | 0.01078 |
| both | 26 | 0.01059 |
| combination (l = 0.305, m = 0.852) | 26 | 0.00580 |
| shrunken additive (m0 = 0.961) | 26 | 0.00666 |
| combination without STACK (l = 0, m = 0.852) | 26 | 0.00567 |

## Paired differences

B minus A per pair, so positive means A is better; bootstrap 95% interval for the median (10,000 resamples); ties are differences within 1% of B's value.

| A vs B | pairs | median | 95% interval | A better / tie / B better |
|---|---|---|---|---|
| both vs shared_ttt | 26 | +0.00071 | [+0.00003, +0.00118] | 17 / 2 / 7 |
| both vs shared | 26 | +0.00125 | [+0.00095, +0.00183] | 22 / 2 / 2 |
| shared_ttt vs shared | 26 | +0.00087 | [+0.00039, +0.00123] | 18 / 4 / 4 |
| both vs additive | 26 | -0.00472 | [-0.01255, -0.00207] | 6 / 0 / 20 |
| combination (l = 0.305, m = 0.852) vs additive | 26 | +0.00021 | [+0.00001, +0.00053] | 17 / 3 / 6 |
| combination (l = 0.305, m = 0.852) vs shrunken additive (m0 = 0.961) | 26 | +0.00004 | [-0.00012, +0.00041] | 13 / 4 / 9 |
| combination (l = 0.305, m = 0.852) vs combination without STACK (l = 0, m = 0.852) | 26 | +0.00003 | [-0.00018, +0.00069] | 12 / 3 / 11 |
| shrunken additive (m0 = 0.961) vs additive | 26 | +0.00008 | [-0.00011, +0.00026] | 14 / 2 / 10 |
| combination (l = 0.305, m = 0.852) vs both | 26 | +0.00489 | [+0.00263, +0.01298] | 22 / 0 / 4 |
