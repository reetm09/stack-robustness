# Size and direction of the predicted change (21 validation doubles)

Written by `ttt/scripts/diagnose_shift.py`; definitions in its docstring. Medians over pairs; wMSE on `stack_genes`, diff-scored, T = 1.

| arm | wMSE | additive | size (projection on additive) | cosine with true change | best factor in hindsight: wMSE | one factor, left out: factor, wMSE | combination, left out: l, m, wMSE | combination better / tie / worse than additive |
|---|---|---|---|---|---|---|---|---|
| icl | 0.02501 | 0.00935 | -0.02 | -0.09 | 0.01774 | -1.94, 0.02713 | -0.51, 0.93, 0.00915 | 10 / 2 / 9 |
| shared | 0.01668 | 0.00935 | 0.32 | 0.74 | 0.00973 | 1.71, 0.01503 | 0.00, 0.96, 0.00977 | 7 / 2 / 12 |
| ttt | 0.02231 | 0.00935 | 0.00 | 0.01 | 0.02097 | 0.18, 0.02199 | -0.50, 0.98, 0.00899 | 7 / 3 / 11 |
| shared_ttt | 0.01544 | 0.00935 | 0.33 | 0.69 | 0.00947 | 1.54, 0.01403 | 0.09, 0.93, 0.00955 | 5 / 5 / 11 |
