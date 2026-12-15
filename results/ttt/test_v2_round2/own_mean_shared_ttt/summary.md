# Norman test doubles: ICL, shared adapter, TTT

26 doubles, 105 training doubles. Settings in args.json.

## Panel `stack_genes`

Median score:

| metric | control_baseline | mean_baseline | additive | technical_duplicate | interpolated_duplicate | query | shared_ttt_T1_diff | shared_ttt_T1_raw |
|---|---|---|---|---|---|---|---|---|
| pearson_deltactrl | nan | 0.699 | 0.828 | 0.838 | 0.829 | 0.807 | 0.811 | 0.772 |
| spearman_deltactrl_de | nan | 0.811 | 0.899 | 0.910 | 0.899 | 0.885 | 0.879 | 0.861 |
| de_pr_auc | 0.040 | 0.520 | 0.686 | 0.703 | 0.654 | 0.663 | 0.639 | 0.602 |
| direction_agreement | 0.000 | 0.924 | 0.988 | 0.987 | 0.975 | 0.983 | 0.983 | 0.964 |
| top_overlap | 0.000 | 0.250 | 0.575 | 0.600 | 0.625 | 0.550 | 0.525 | 0.450 |
| mse | 0.003 | 0.002 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| mae | 0.024 | 0.020 | 0.017 | 0.016 | 0.016 | 0.018 | 0.017 | 0.018 |
| wmse | 0.055 | 0.046 | 0.007 | 0.002 | 0.005 | 0.015 | 0.011 | 0.012 |
| pearson_deltapert | -0.179 | nan | 0.699 | 0.746 | 0.680 | 0.575 | 0.656 | 0.615 |
| pearson_deltactrl_top | nan | 0.640 | 0.948 | 0.980 | 0.960 | 0.948 | 0.948 | 0.924 |
| pearson_deltapert_top | -0.366 | nan | 0.911 | 0.969 | 0.937 | 0.872 | 0.886 | 0.871 |
| nir | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 | 0.880 | 1.000 | 1.000 |

Median share of the gap closed:

| metric | control_baseline | mean_baseline | additive | technical_duplicate | interpolated_duplicate | query | shared_ttt_T1_diff | shared_ttt_T1_raw |
|---|---|---|---|---|---|---|---|---|
| pearson_deltactrl | nan | 0.000 | 0.497 | 0.493 | 0.415 | 0.434 | 0.372 | 0.310 |
| spearman_deltactrl_de | nan | 0.000 | 0.421 | 0.480 | 0.411 | 0.323 | 0.298 | 0.236 |
| de_pr_auc | -1.000 | 0.000 | 0.321 | 0.329 | 0.254 | 0.286 | 0.251 | 0.198 |
| direction_agreement | -1.000 | 0.000 | 0.882 | 0.895 | 0.706 | 0.787 | 0.750 | 0.625 |
| top_overlap | -0.333 | 0.000 | 0.446 | 0.515 | 0.456 | 0.441 | 0.289 | 0.272 |
| mse | -0.656 | 0.000 | 0.389 | 0.493 | 0.421 | 0.321 | 0.423 | 0.315 |
| mae | -0.275 | 0.000 | 0.104 | 0.107 | 0.101 | 0.069 | 0.124 | 0.079 |
| wmse | -0.449 | 0.000 | 0.836 | 0.925 | 0.861 | 0.629 | 0.707 | 0.698 |
| pearson_deltapert | 0.000 | nan | 0.748 | 0.748 | 0.682 | 0.589 | 0.668 | 0.606 |
| pearson_deltactrl_top | nan | 0.000 | 0.855 | 0.929 | 0.823 | 0.867 | 0.839 | 0.751 |
| pearson_deltapert_top | 0.000 | nan | 0.924 | 0.980 | 0.960 | 0.885 | 0.894 | 0.875 |
| nir | -0.024 | 0.000 | 1.000 | 1.000 | 1.000 | 0.784 | 1.000 | 1.000 |

## Panel `hvg2000`

Median score:

| metric | control_baseline | mean_baseline | additive | technical_duplicate | interpolated_duplicate | query | shared_ttt_T1_diff | shared_ttt_T1_raw |
|---|---|---|---|---|---|---|---|---|
| pearson_deltactrl | nan | 0.657 | 0.910 | 0.939 | 0.915 | 0.896 | 0.896 | 0.843 |
| spearman_deltactrl_de | nan | 0.755 | 0.924 | 0.951 | 0.943 | 0.916 | 0.908 | 0.898 |
| de_pr_auc | 0.067 | 0.583 | 0.820 | 0.831 | 0.791 | 0.814 | 0.786 | 0.729 |
| direction_agreement | 0.000 | 0.866 | 0.987 | 0.995 | 0.976 | 0.984 | 0.978 | 0.949 |
| top_overlap | 0.000 | 0.250 | 0.625 | 0.650 | 0.675 | 0.600 | 0.600 | 0.500 |
| mse | 0.006 | 0.005 | 0.002 | 0.001 | 0.001 | 0.002 | 0.002 | 0.002 |
| mae | 0.031 | 0.024 | 0.018 | 0.013 | 0.016 | 0.019 | 0.018 | 0.019 |
| wmse | 0.163 | 0.139 | 0.015 | 0.004 | 0.009 | 0.045 | 0.028 | 0.030 |
| pearson_deltapert | -0.206 | nan | 0.853 | 0.913 | 0.859 | 0.723 | 0.782 | 0.739 |
| pearson_deltactrl_top | nan | 0.545 | 0.947 | 0.980 | 0.952 | 0.944 | 0.937 | 0.913 |
| pearson_deltapert_top | -0.262 | nan | 0.911 | 0.970 | 0.931 | 0.868 | 0.890 | 0.858 |
| nir | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 | 0.960 | 1.000 | 1.000 |

Median share of the gap closed:

| metric | control_baseline | mean_baseline | additive | technical_duplicate | interpolated_duplicate | query | shared_ttt_T1_diff | shared_ttt_T1_raw |
|---|---|---|---|---|---|---|---|---|
| pearson_deltactrl | nan | 0.000 | 0.719 | 0.832 | 0.736 | 0.670 | 0.704 | 0.568 |
| spearman_deltactrl_de | nan | 0.000 | 0.695 | 0.823 | 0.772 | 0.659 | 0.639 | 0.555 |
| de_pr_auc | -1.000 | 0.000 | 0.553 | 0.615 | 0.507 | 0.523 | 0.470 | 0.331 |
| direction_agreement | -1.000 | 0.000 | 0.917 | 0.981 | 0.778 | 0.895 | 0.833 | 0.660 |
| top_overlap | -0.333 | 0.000 | 0.425 | 0.500 | 0.500 | 0.429 | 0.392 | 0.276 |
| mse | -0.573 | 0.000 | 0.659 | 0.823 | 0.710 | 0.487 | 0.567 | 0.539 |
| mae | -0.233 | 0.000 | 0.307 | 0.443 | 0.295 | 0.251 | 0.301 | 0.260 |
| wmse | -0.279 | 0.000 | 0.869 | 0.961 | 0.941 | 0.660 | 0.730 | 0.765 |
| pearson_deltapert | 0.000 | nan | 0.835 | 0.925 | 0.881 | 0.760 | 0.782 | 0.747 |
| pearson_deltactrl_top | nan | 0.000 | 0.862 | 0.938 | 0.873 | 0.861 | 0.846 | 0.756 |
| pearson_deltapert_top | 0.000 | nan | 0.921 | 0.979 | 0.953 | 0.882 | 0.883 | 0.885 |
| nir | -0.081 | 0.000 | 1.000 | 1.000 | 1.000 | 0.923 | 1.000 | 1.000 |
