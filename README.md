# CS 182/282 Final Project

Code, stored results and paper tables for our CS182/282 final project on in-context learning with STACK
for single-cell perturbation prediction. The folders:

| folder | what it holds |
|---|---|
| [`src/stack_robustness/`](src/stack_robustness/README.md) | scoring code shared by every analysis: targets, controls, metrics, and their definitions |
| `ttt/` | loading STACK, LoRA, adaptation and generation code reused by the analyses |
| `compositional/` | combinatorial perturbations (Norman et al. 2019) |
| `cellline/` | cross-cell-line transfer, HEK293T to HCT116 (X-Atlas/Orion) |
| `robustness/` | robustness to data quality (OpenProblems PBMC) |
| `splits/`, `results/` | the fixed splits, and the stored scores behind the paper |

**To reproduce a result, start with [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md):** it gives the
environment, inputs, commands and numbers to check for each analysis, and links to that
analysis's own README.
