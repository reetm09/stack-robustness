# Size and direction of the predicted change (21 validation doubles)

Written by `ttt/scripts/diagnose_shift.py`; definitions in its docstring. Medians over pairs; wMSE on `stack_genes`, diff-scored, T = 1.

| arm | wMSE | additive | size (projection on additive) | cosine with true change | best factor in hindsight: wMSE | one factor, left out: factor, wMSE | combination, left out: l, m, wMSE | combination better / tie / worse than additive |
|---|---|---|---|---|---|---|---|---|
| shared | 0.01668 | 0.00935 | 0.32 | 0.74 | 0.00973 | 1.71, 0.01503 | 0.00, 0.96, 0.00977 | 7 / 2 / 12 |
| shared_ttt | 0.01544 | 0.00935 | 0.33 | 0.69 | 0.00947 | 1.54, 0.01403 | 0.09, 0.93, 0.00955 | 5 / 5 / 11 |
| shared_ttt, Colab rerun | 0.01508 | 0.00935 | 0.30 | 0.69 | 0.00920 | 1.52, 0.01375 | 0.09, 0.93, 0.00963 | 7 / 2 / 12 |
| pseudobulk | 0.01423 | 0.00935 | 0.33 | 0.74 | 0.00871 | 1.55, 0.01279 | 0.15, 0.91, 0.00939 | 8 / 4 / 9 |
| own tasks | 0.01585 | 0.00935 | 0.35 | 0.73 | 0.00963 | 1.74, 0.01411 | 0.23, 0.88, 0.00893 | 11 / 4 / 6 |
| both | 0.01518 | 0.00935 | 0.40 | 0.77 | 0.00927 | 1.76, 0.01296 | 0.30, 0.85, 0.00895 | 13 / 2 / 6 |
| both, W = 300 | 0.01325 | 0.00935 | 0.38 | 0.77 | 0.00908 | 1.68, 0.01123 | 0.45, 0.78, 0.00831 | 11 / 4 / 6 |
| both, W = 1000 | 0.01165 | 0.00935 | 0.45 | 0.76 | 0.00890 | 1.60, 0.01076 | 0.48, 0.76, 0.00858 | 12 / 2 / 7 |
| both, W = 300, 8 draws | 0.01311 | 0.00935 | 0.38 | 0.78 | 0.00859 | 1.70, 0.01141 | 0.45, 0.78, 0.00832 | 11 / 3 / 7 |
| both, W = 3000 | pending (0 of 21 pairs) | | | | | | | |
| both, W = 10000 | pending (0 of 21 pairs) | | | | | | | |
| both, random pairs | 0.01528 | 0.00935 | 0.35 | 0.71 | 0.01050 | 1.85, 0.01394 | 0.19, 0.90, 0.00977 | 10 / 2 / 9 |
| shared, both | 0.01685 | 0.00935 | 0.31 | 0.73 | 0.01042 | 1.93, 0.01466 | -0.01, 0.96, 0.00986 | 5 / 2 / 14 |
| shared, both + TTT, both | 0.01452 | 0.00935 | 0.38 | 0.78 | 0.00928 | 1.77, 0.01287 | 0.27, 0.87, 0.00890 | 11 / 4 / 6 |
