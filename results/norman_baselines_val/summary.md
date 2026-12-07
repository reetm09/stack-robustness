# Norman et al. (2019) baselines, Study 2 setup, val split (seed 0)

21 held-out (val) doubles scored against their truth half; 189 training conditions (all singles plus 84 doubles); 11855 control cells.

## Panel `stack_genes` (11789 genes)

Median score over held-out doubles:

| metric | control_baseline | mean_baseline | additive | technical_duplicate | interpolated_duplicate |
|---|---|---|---|---|---|
| pearson_deltactrl | nan | 0.697 | 0.848 | 0.862 | 0.849 |
| spearman_deltactrl_de | nan | 0.760 | 0.879 | 0.878 | 0.877 |
| de_pr_auc | 0.042 | 0.573 | 0.700 | 0.726 | 0.673 |
| direction_agreement | 0.000 | 0.920 | 0.993 | 0.989 | 0.978 |
| top_overlap | 0.000 | 0.200 | 0.550 | 0.650 | 0.650 |
| mse | 0.004 | 0.002 | 0.001 | 0.001 | 0.001 |
| mae | 0.026 | 0.020 | 0.017 | 0.017 | 0.017 |
| wmse | 0.067 | 0.046 | 0.009 | 0.002 | 0.004 |
| pearson_deltapert | -0.254 | nan | 0.718 | 0.763 | 0.722 |
| pearson_deltactrl_top | nan | 0.684 | 0.960 | 0.985 | 0.964 |
| pearson_deltapert_top | -0.528 | nan | 0.942 | 0.975 | 0.936 |
| nir | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 |

Median share of the gap from each metric's negative control to a perfect score (the `interpolated_duplicate` column is Miller et al.'s dynamic range fraction):

| metric | control_baseline | mean_baseline | additive | technical_duplicate | interpolated_duplicate |
|---|---|---|---|---|---|
| pearson_deltactrl | nan | 0.000 | 0.421 | 0.489 | 0.387 |
| spearman_deltactrl_de | nan | 0.000 | 0.412 | 0.453 | 0.355 |
| de_pr_auc | -1.000 | 0.000 | 0.309 | 0.355 | 0.214 |
| direction_agreement | -1.000 | 0.000 | 0.929 | 0.810 | 0.721 |
| top_overlap | -0.250 | 0.000 | 0.357 | 0.500 | 0.500 |
| mse | -0.579 | 0.000 | 0.450 | 0.518 | 0.514 |
| mae | -0.256 | 0.000 | 0.124 | 0.116 | 0.130 |
| wmse | -0.391 | 0.000 | 0.844 | 0.921 | 0.854 |
| pearson_deltapert | 0.000 | nan | 0.797 | 0.828 | 0.777 |
| pearson_deltactrl_top | nan | 0.000 | 0.873 | 0.950 | 0.867 |
| pearson_deltapert_top | 0.000 | nan | 0.957 | 0.982 | 0.956 |
| nir | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 |

## Panel `hvg2000` (2000 genes)

Median score over held-out doubles:

| metric | control_baseline | mean_baseline | additive | technical_duplicate | interpolated_duplicate |
|---|---|---|---|---|---|
| pearson_deltactrl | nan | 0.630 | 0.917 | 0.947 | 0.902 |
| spearman_deltactrl_de | nan | 0.754 | 0.935 | 0.954 | 0.947 |
| de_pr_auc | 0.070 | 0.587 | 0.806 | 0.844 | 0.791 |
| direction_agreement | 0.000 | 0.867 | 0.990 | 0.996 | 0.967 |
| top_overlap | 0.000 | 0.300 | 0.650 | 0.700 | 0.700 |
| mse | 0.012 | 0.007 | 0.002 | 0.001 | 0.001 |
| mae | 0.034 | 0.028 | 0.018 | 0.013 | 0.015 |
| wmse | 0.206 | 0.150 | 0.017 | 0.003 | 0.006 |
| pearson_deltapert | -0.280 | nan | 0.846 | 0.910 | 0.869 |
| pearson_deltactrl_top | nan | 0.650 | 0.961 | 0.984 | 0.953 |
| pearson_deltapert_top | -0.412 | nan | 0.937 | 0.976 | 0.943 |
| nir | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 |

Median share of the gap from each metric's negative control to a perfect score (the `interpolated_duplicate` column is Miller et al.'s dynamic range fraction):

| metric | control_baseline | mean_baseline | additive | technical_duplicate | interpolated_duplicate |
|---|---|---|---|---|---|
| pearson_deltactrl | nan | 0.000 | 0.661 | 0.846 | 0.729 |
| spearman_deltactrl_de | nan | 0.000 | 0.636 | 0.830 | 0.750 |
| de_pr_auc | -1.000 | 0.000 | 0.552 | 0.660 | 0.486 |
| direction_agreement | -1.000 | 0.000 | 0.944 | 0.980 | 0.826 |
| top_overlap | -0.333 | 0.000 | 0.471 | 0.600 | 0.533 |
| mse | -0.492 | 0.000 | 0.666 | 0.818 | 0.751 |
| mae | -0.212 | 0.000 | 0.362 | 0.492 | 0.351 |
| wmse | -0.296 | 0.000 | 0.895 | 0.972 | 0.940 |
| pearson_deltapert | 0.000 | nan | 0.880 | 0.932 | 0.881 |
| pearson_deltactrl_top | nan | 0.000 | 0.889 | 0.955 | 0.889 |
| pearson_deltapert_top | 0.000 | nan | 0.957 | 0.982 | 0.946 |
| nir | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 |
