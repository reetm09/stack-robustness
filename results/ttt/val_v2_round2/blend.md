# Does STACK's extra change track the departure from additivity? (21 validation doubles)

Written by `ttt/scripts/blend_analysis.py`; definitions in its docstring. Exploratory and post hoc. Medians over pairs; the blend's weights are fitted with each pair left out. Gains are the additive baseline's error minus the blend's, so positive favours the blend; intervals are bootstrap 95% (10,000 resamples of pairs).

| run | interaction cosine: median, pairs above 0 | blend gain in wMSE: median [interval] | Spearman of gain with additive error | blend gain in unweighted MSE: median [interval] |
|---|---|---|---|---|
| shared | +0.149, 12 of 21 | -0.00015 [-0.00055, +0.00002] | -0.38 | +0.000007 [-0.000011, +0.000021] |
| shared_ttt | +0.125, 15 of 21 | -0.00010 [-0.00030, +0.00004] | -0.40 | +0.000016 [+0.000004, +0.000027] |
| shared_ttt, Colab rerun | +0.143, 16 of 21 | -0.00016 [-0.00030, +0.00002] | -0.42 | +0.000018 [+0.000001, +0.000027] |
| pseudobulk | +0.167, 16 of 21 | +0.00001 [-0.00046, +0.00013] | -0.44 | +0.000025 [+0.000012, +0.000042] |
| own tasks | +0.092, 15 of 21 | +0.00003 [-0.00009, +0.00024] | -0.42 | +0.000024 [+0.000018, +0.000042] |
| both | +0.109, 16 of 21 | +0.00010 [+0.00000, +0.00037] | -0.41 | +0.000037 [+0.000029, +0.000050] |
| both, W = 300 | +0.106, 15 of 21 | +0.00023 [-0.00008, +0.00052] | -0.24 | +0.000052 [+0.000030, +0.000071] |
| both, W = 1000 | +0.122, 15 of 21 | +0.00031 [-0.00004, +0.00067] | -0.15 | +0.000065 [+0.000049, +0.000080] |
| both, W = 300, 8 draws | +0.103, 15 of 21 | +0.00023 [-0.00008, +0.00051] | -0.24 | +0.000050 [+0.000043, +0.000073] |
| both, random pairs | +0.150, 12 of 21 | +0.00000 [-0.00082, +0.00016] | -0.45 | +0.000022 [+0.000014, +0.000035] |
| shared, both | +0.106, 12 of 21 | -0.00030 [-0.00066, -0.00002] | -0.33 | +0.000008 [-0.000015, +0.000016] |
| shared, both + TTT, both | +0.142, 16 of 21 | +0.00002 [-0.00009, +0.00024] | -0.42 | +0.000035 [+0.000025, +0.000054] |
