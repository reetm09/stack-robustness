# Exploratory round 2 on the validation doubles

Median wmse on `stack_genes` (lower is better), T = 1, diff-scored unless marked raw. PROTOCOL.md, "Exploratory round 2", fixes how these are read.

| run | pairs | median |
|---|---|---|
| additive | 21 | 0.00935 |
| shared | 21 | 0.01668 |
| shared_ttt | 21 | 0.01544 |
| shared_ttt, Colab rerun | 21 | 0.01508 |
| pseudobulk | 21 | 0.01423 |
| own tasks | 21 | 0.01585 |
| both | 21 | 0.01518 |
| both, random pairs | 21 | 0.01528 |
| both, W = 300 | 21 | 0.01325 |
| both, W = 1000 | 21 | 0.01165 |
| both, W = 300, 8 draws | 21 | 0.01311 |
| both, W = 3000 | 21 | 0.01087 |
| both, W = 10000 | 21 | 0.01049 |
| both, W = 10000, lr 1e-3 | 21 | 0.01406 |
| shared, both | 21 | 0.01685 |
| shared, both + TTT, both | 21 | 0.01452 |
| shared_ttt (raw) | 21 | 0.01572 |
| pseudobulk (raw) | 21 | 0.01588 |
| both (raw) | 21 | 0.01478 |

## Paired differences

B minus A per pair, so positive means A is better; bootstrap 95% interval for the median (10,000 resamples); ties are differences within 1% of B's value.

| A vs B | pairs | median | 95% interval | A better / tie / B better |
|---|---|---|---|---|
| shared_ttt, Colab rerun vs shared_ttt | 21 | +0.00001 | [-0.00053, +0.00036] | 10 / 3 / 8 |
| pseudobulk vs shared_ttt | 21 | +0.00027 | [+0.00004, +0.00190] | 13 / 4 / 4 |
| own tasks vs shared_ttt | 21 | +0.00051 | [-0.00018, +0.00094] | 13 / 1 / 7 |
| both vs shared_ttt | 21 | +0.00085 | [+0.00031, +0.00163] | 15 / 1 / 5 |
| pseudobulk vs shared_ttt, Colab rerun | 21 | +0.00062 | [+0.00028, +0.00106] | 16 / 2 / 3 |
| own tasks vs shared_ttt, Colab rerun | 21 | +0.00048 | [+0.00006, +0.00120] | 15 / 0 / 6 |
| both vs shared_ttt, Colab rerun | 21 | +0.00106 | [+0.00031, +0.00227] | 16 / 0 / 5 |
| both vs both, random pairs | 21 | +0.00083 | [+0.00011, +0.00157] | 15 / 1 / 5 |
| both, W = 300 vs shared_ttt | 21 | +0.00128 | [+0.00055, +0.00233] | 18 / 1 / 2 |
| both, W = 300 vs both | 21 | +0.00018 | [-0.00018, +0.00096] | 12 / 1 / 8 |
| both, W = 1000 vs shared_ttt | 21 | +0.00186 | [+0.00085, +0.00291] | 19 / 0 / 2 |
| both, W = 1000 vs both, W = 300 | 21 | +0.00046 | [+0.00021, +0.00069] | 16 / 4 / 1 |
| both, W = 300, 8 draws vs both, W = 300 | 21 | -0.00001 | [-0.00004, +0.00002] | 4 / 13 / 4 |
| both, W = 1000 vs additive | 21 | -0.00393 | [-0.00674, -0.00271] | 2 / 0 / 19 |
| both, W = 3000 vs both, W = 1000 | 21 | +0.00029 | [+0.00016, +0.00049] | 16 / 5 / 0 |
| both, W = 10000 vs both, W = 1000 | 21 | +0.00037 | [+0.00019, +0.00068] | 16 / 3 / 2 |
| both, W = 10000 vs both, W = 3000 | 21 | +0.00011 | [+0.00003, +0.00019] | 9 / 11 / 1 |
| both, W = 3000 vs shared_ttt | 21 | +0.00215 | [+0.00121, +0.00294] | 19 / 0 / 2 |
| both, W = 10000 vs shared_ttt | 21 | +0.00233 | [+0.00115, +0.00320] | 19 / 0 / 2 |
| both, W = 3000 vs additive | 21 | -0.00343 | [-0.00675, -0.00193] | 2 / 0 / 19 |
| both, W = 10000 vs additive | 21 | -0.00325 | [-0.00680, -0.00155] | 2 / 0 / 19 |
| both, W = 10000, lr 1e-3 vs both, W = 10000 | 21 | -0.00018 | [-0.00108, -0.00000] | 5 / 3 / 13 |
| both, W = 10000, lr 1e-3 vs shared_ttt | 21 | +0.00202 | [+0.00101, +0.00323] | 18 / 0 / 3 |
| both, W = 10000, lr 1e-3 vs additive | 21 | -0.00428 | [-0.00716, -0.00285] | 2 / 0 / 19 |
| both vs shared | 21 | +0.00137 | [+0.00082, +0.00234] | 19 / 0 / 2 |
| shared_ttt vs shared | 21 | +0.00058 | [-0.00009, +0.00132] | 14 / 2 / 5 |
| both vs additive | 21 | -0.00624 | [-0.00752, -0.00395] | 2 / 0 / 19 |
| pseudobulk vs additive | 21 | -0.00709 | [-0.01223, -0.00346] | 2 / 0 / 19 |
| both (raw) vs both | 21 | -0.00125 | [-0.00315, +0.00131] | 7 / 1 / 13 |
| shared, both vs shared | 21 | +0.00010 | [-0.00026, +0.00103] | 10 / 2 / 9 |
| shared, both + TTT, both vs shared, both | 21 | +0.00100 | [+0.00022, +0.00199] | 15 / 0 / 6 |
| shared, both + TTT, both vs both | 21 | +0.00001 | [-0.00018, +0.00066] | 9 / 4 / 8 |
| shared, both + TTT, both vs additive | 21 | -0.00576 | [-0.00807, -0.00355] | 2 / 0 / 19 |
