# A STACK-free linear prior against the STACK blend (both, 21 validation doubles)

Written by `ttt/scripts/linear_prior.py`; definitions in its docstring. Exploratory and post hoc. 105 training singles; k chosen per left-out pair from [2, 5, 10, 20, 40] (median 20, range 2 to 40).

| predictor | median wMSE |
|---|---|
| additive | 0.00935 |
| linear prior | 0.00916 |
| STACK blend | 0.00895 |
| STACK on top of the linear prior | 0.00969 |

B minus A per pair, so positive means A is better; bootstrap 95% interval (10,000 resamples); ties within 1% of B.

| A vs B | median | 95% interval | A better / tie / B better |
|---|---|---|---|
| linear prior vs additive | -0.00062 | [-0.00121, -0.00026] | 3 / 0 / 18 |
| STACK blend vs additive | +0.00010 | [+0.00000, +0.00037] | 13 / 2 / 6 |
| STACK blend vs linear prior | +0.00062 | [+0.00018, +0.00119] | 17 / 1 / 3 |
| STACK on top of the linear prior vs linear prior | +0.00059 | [-0.00004, +0.00089] | 13 / 1 / 7 |
