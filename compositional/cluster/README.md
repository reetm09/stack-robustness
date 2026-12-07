# Running Experiment 2 on the GPU machine (GPU2)

## In short

STACK itself (steps 6–8) runs on the team's shared GPU machine, GPU2, the same way teammate Soo
runs Study 1. You log in, pick a free GPU, and run our scripts by hand inside `tmux`, so they keep
going after you log out. There is no job queue. Everything else (scoring, tables) still runs on the
laptop or on GPU2's CPU.

Three one-time things, then a check:
1. **Copy** the repo and the data to GPU2.
2. **Set up** the conda env with `setup.sh`, once.
3. **Point** at the STACK checkpoint (ask Soo where it lives on GPU2).
4. **Check** with `check.sh` before every new stage.

## Files here

| file | what it is |
|---|---|
| `env/cs282_environment.yml` | Soo's tested conda environment for GPU2, **unchanged** |
| `env/requirements.txt` | the same pip packages with versions (reference) |
| `env/SOO_ENV_README.md` | Soo's notes on the environment (read this) |
| `setup.sh` | one-time setup: env `stack-comp` from Soo's file, our packages, checks, tests |
| `common.sh` | shared settings sourced by every run script (env, paths); adapted from Soo's |
| `check.sh` | pre-flight check: env, model, data, contexts; no GPU, no data read |
| `smoke.sh <gpu>` | step 6 smoke test: frozen STACK on 3 S-all pairs, both orders, quick score |
| `s_all.sh <gpu>` | step 7: frozen STACK on S-all (131 pairs) + singles + embeddings, then S-shared |
| `s_gene.sh mini\|sweep\|final <gpu> ["<seeds>"]` | step 8: fine-tuned STACK on S-gene (mini check, validation sweep, final test runs) |

Every run script accepts `--dry-run` (as the last argument), which prints the commands without running them.

## Step by step

### 1. Copy the repo and the data
Clone our branch anywhere on GPU2. The scripts work out every path from the repo's location:

    git clone -b reet https://github.com/reetm09/stack-robustness.git
    cd stack-robustness

The data is git-ignored, so copy it from the laptop:

| what | path inside the repo | size | needed for |
|---|---|---|---|
| Norman data | `data/raw/norman/NormanWeissman2019_filtered.h5ad` | 666 MB | STACK inputs |
| STACK vocab | `data/raw/stack_vocab/` | 1 MB | STACK inputs |
| contexts + profile cache | `data/processed/compositional/` | 747 MB | scoring (saves ~40 min of rebuilding) |

    # from the laptop, in stack-robustness/ (replace <user>@<gpu2-host> and <repo-on-gpu2>)
    rsync -av --progress data/raw/norman data/raw/stack_vocab <user>@<gpu2-host>:<repo-on-gpu2>/data/raw/
    rsync -av --progress data/processed/compositional <user>@<gpu2-host>:<repo-on-gpu2>/data/processed/

### 2. Set up the environment (once)

    bash compositional/cluster/setup.sh

This:
1. creates the conda env **`stack-comp`** from `env/cs282_environment.yml` and sets
   `LD_LIBRARY_PATH` as Soo's README requires;
2. installs our three packages editable with `--no-deps`, so pip can't change torch:
   - `stack_robustness` (shared);
   - `stack_compositional` (ours);
   - `stack_ttt` (generic parts only; decision D1 in PLAN.md, no TTT arm is run);
3. checks the imports, torch == 2.14.1+cu126, and whether a GPU is visible;
4. runs our tests on the CPU (all must pass; the torch-only test runs here, not on the laptop);
5. writes `results/compositional/cluster_versions.txt`.

Re-running it is safe; an existing env is reused. **Never upgrade torch on GPU2.** Its driver
supports CUDA 12.2 at most (Soo's README).

### 3. The STACK checkpoint (download on GPU2, not on the laptop)
We use **Stack-Large-Aligned**, the same model as Study 1, from Arc Institute's Hugging Face page
<https://huggingface.co/arcinstitute/Stack-Large-Aligned>. Download it **on GPU2**; the laptop never
needs it. `huggingface_hub` (the `hf` command) is already in the env.

    conda activate stack-comp
    cd <repo-on-gpu2>
    hf download arcinstitute/Stack-Large-Aligned --local-dir data/raw/stack/Stack-Large-Aligned
    ls -lh data/raw/stack/Stack-Large-Aligned       # find the checkpoint file (.ckpt)

If it asks you to log in or accept terms, run `hf auth login` (with a Hugging Face access token)
and accept the model's terms on its web page, then repeat the download.

Then point our scripts at the checkpoint, either way:

    # a) a link at the default path that every script uses
    ln -s "$PWD/data/raw/stack/Stack-Large-Aligned/<the .ckpt file>" data/raw/stack/bc_large_aligned.ckpt
    # b) or, per shell session
    export STACK_CKPT=$PWD/data/raw/stack/Stack-Large-Aligned/<the .ckpt file>

(Soo also has a copy under `~/CS282/data/raw/stack/bc_large_aligned.ckpt`; pointing `STACK_CKPT`
there also works and saves the download.) `data/` is git-ignored, so the checkpoint is never
committed.

### 4. Check before running

    bash compositional/cluster/check.sh

Every line should say `ok`.

### 5. Running a stage (from step 6 on)

    nvidia-smi                       # pick a GPU nobody is using (low memory use, no processes)
    tmux new -s exp2                 # the run survives logout; re-attach with: tmux attach -t exp2
    bash compositional/cluster/smoke.sh 3     # e.g. on GPU 3; a few minutes
    # if the smoke test looks sane (see below), then:
    bash compositional/cluster/s_all.sh 3

**What a sane smoke test looks like.** The last lines print the median wMSE of three versions on
the 3 pairs:
- `stack_frozen_query` is the query cells unchanged, the floor;
- `stack_frozen_raw` and `stack_frozen_diff` are STACK's predictions.

Expect numbers of the same order as the additive baseline in EVALUATION.md (about 0.01–0.05),
not 1,000× larger, and no errors. Send me `results/compositional/logs/stack_smoke.log` and
`results/compositional/stack/smoke/run.json`.

Logs go to `results/compositional/logs/`, and outputs to `results/compositional/<split>/`.

### 6. Fine-tuning on S-gene (step 8)

**In short:** STACK is fine-tuned on each seed's training pairs, in both orders, to teach it the
composition task. During the sweep it is graded on the validation pairs every 500 steps, and those
grades pick the settings. Test pairs are predicted only once, at the very end. The full plan is in
`compositional/STEP8_PLAN.md`.

1. **Weights & Biases (optional):** run `wandb login` once. Runs go to project `stack-exp2`,
   grouped as `mini`, `sweep_final_block`, `sweep_all_cross_cell` and so on. Set `WANDB=0` to
   turn it off, or `WANDB_MODE=offline` to keep everything on the machine.
2. **Mini run** (about 5 minutes; checks that training, validation and saving work with the real model):

       bash compositional/cluster/s_gene.sh mini 7

   What it should show:
   - `check step 0` wMSE close to frozen STACK on the same pairs;
   - the loss changing over the 20 steps;
   - files in `results/compositional/stack/finetune/mini/`.

   Send me `results/compositional/logs/finetune_mini_s_gene_seed0_val_final_block.log`.
3. **Sweep** (10 runs: 5 seeds × 2 scopes, about 30 min each). Spread it over free GPUs, one tmux
   window each:

       bash compositional/cluster/s_gene.sh sweep 4 "0 1"
       bash compositional/cluster/s_gene.sh sweep 5 "2 3"
       bash compositional/cluster/s_gene.sh sweep 7 "4"

   A stopped sweep can be restarted with the same command; finished runs are skipped.
4. **Final** (only after the settings are chosen and `PROTOCOL.md` is frozen):

       SCOPE=<scope> STOP_AT=<step> bash compositional/cluster/s_gene.sh final 4 "0 1 2 3 4"

Outputs:
- sweep: `results/compositional/stack/finetune/sweep/<split>_<scope>/` holds `val_curve.jsonl`,
  `val_scores.csv`, `history.jsonl`, `adapter_step*.pt` and `run.json`;
- final: `.../finetune/final/<split>_<scope>_stop<N>/` holds `finetuned.npz` and `scores.csv`.

## Technical details
- `common.sh`:
  - sets `TORCH_DISABLE_NATIVE_JIT=1` (Triton kernel compilation needs a C compiler on the GPU node;
    `ttt/README.md`, cluster notes);
  - activates the env instead of calling its python directly, so `LD_LIBRARY_PATH` applies.
- Path variables you can override before running any script:
  - `STACK_CKPT`, `STACK_VOCAB`, `NORMAN_H5AD`, `CONTEXTS`, `SPLITS`, `LOGS`;
  - `ENV_NAME` (default `stack-comp`), `CONDA_SH` (default `~/miniforge3/etc/profile.d/conda.sh`).
- **Credit:** the approach (direct GPU runs, a sourced `common.sh`, a plan-only check) is copied
  and adapted from Soo's Study 1 scripts (`origin/Soo:results/cellline/full/scripts/`, commit
  93ce2de). It is not merged from that branch.
