"""Choose the fine-tuning settings from the S-gene validation sweep (step 8, item 9; CPU).

In short: the sweep trained STACK on each seed's training pairs with two scopes and graded the
validation pairs every 500 steps, for both outputs (raw, diff). This reads those grades, averages
them over the 5 seeds, and picks the best setting by the rule fixed in PROTOCOL.md. It only reports:
the choice is copied into PROTOCOL.md by hand, after Reet approves, and only then are the test
pairs run.

    cd stack-robustness            # repo root
    python compositional/scripts/select_finetune.py

Technical details:
- Input: `results/compositional/stack/finetune/sweep/<split>_<scope>/val_curve.jsonl` (one line per
  check; written by `finetune.Validator`) and that folder's `run.json` (settings, to check that every
  run used the same recipe).
- Candidate = (scope, step, output). Its score = median wMSE over validation pairs (HVG panel, halves
  truth) averaged over the two prompt orders (`wmse_<output>` in val_curve.jsonl), then averaged over
  the seeds (PROTOCOL.md "Selection score").
- Rule (PROTOCOL.md / STEP8_PLAN.md): lowest mean wins; exact ties go to the simpler setting: fewer
  steps, then final_block before all_cross_cell, then diff before raw (diff is the main output, D3).
  Step 0 is frozen STACK (adapters zero) and is reported, not chosen.
- Only candidates present in every seed are eligible; a missing seed is reported, never filled in.
- Checks: every run has the same recipe apart from scope; step 0 is identical across the two scopes
  of a seed (both are frozen STACK).
- Outputs, in `results/compositional/stack/finetune/selection/`:
  - `candidates.csv`: every candidate, its mean and per-seed values, its rank;
  - `per_seed.csv`: long table (seed, scope, step, output, wmse, and the per-seed references);
  - `selection.json`: the choice, the rule, the references, the warnings, the input files;
  - `SELECTION.md`: the same for people ("In short" + "Technical details").
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # stack-robustness/
SWEEP = ROOT / "results/compositional/stack/finetune/sweep"
OUT = ROOT / "results/compositional/stack/finetune/selection"
SCOPE_ORDER = {"final_block": 0, "all_cross_cell": 1}  # simpler first
OUTPUT_ORDER = {"diff": 0, "raw": 1}  # D3: diff is the main output
OUTPUTS = tuple(OUTPUT_ORDER)
RECIPE_KEYS = ("rank", "alpha", "steps", "val_every", "lr", "weight_decay", "schedule", "warmup", "reveal",
               "train_cls", "n_cells", "n_kept", "seed")


def read_sweep(sweep: Path) -> tuple[pd.DataFrame, dict]:
    """Long table (seed, scope, split, step, output, wmse, wmse_query, wmse_additive, ...) and run.json by run."""
    rows, runs = [], {}
    for curve in sorted(sweep.glob("*/val_curve.jsonl")):
        run_dir = curve.parent
        run_json = run_dir / "run.json"
        if not run_json.exists():
            continue  # unfinished run
        info = json.loads(run_json.read_text())
        scope, split = info["config"]["scope"], info["split"]
        seed = int(split.removeprefix("s_gene_seed").removesuffix("_val"))
        runs[run_dir.name] = info
        for line in curve.read_text().splitlines():
            c = json.loads(line)
            for out in OUTPUTS:
                rows.append({"seed": seed, "scope": scope, "split": split, "step": int(c["step"]), "output": out,
                             "wmse": c[f"wmse_{out}"], "wmse_ab": c[f"wmse_{out}_ab"], "wmse_ba": c[f"wmse_{out}_ba"],
                             "wmse_query": c.get("wmse_query"), "wmse_additive": c.get("wmse_additive"),
                             "n_val_pairs": info.get("n_held"), "n_train_pairs": info.get("n_train_pairs")})
    if not rows:
        raise FileNotFoundError(f"no finished sweep runs (val_curve.jsonl + run.json) under {sweep}")
    return pd.DataFrame(rows), runs


def check_runs(long: pd.DataFrame, runs: dict) -> list[str]:
    """Problems that would make the comparison unfair. Empty list = all good."""
    problems = []
    recipes = {name: tuple(info["config"].get(k) for k in RECIPE_KEYS) for name, info in runs.items()}
    if len(set(recipes.values())) > 1:
        problems.append(f"runs differ in recipe ({', '.join(RECIPE_KEYS)}): {recipes}")
    step0 = long[long.step == 0].pivot_table(index=["seed", "output"], columns="scope", values="wmse")
    if step0.shape[1] > 1:
        spread = (step0.max(axis=1) - step0.min(axis=1)).max()
        if spread > 1e-9:
            problems.append(f"step 0 (frozen STACK) differs between scopes by up to {spread:.3g}")
    return problems


def candidates(long: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """One row per (scope, step, output): mean over seeds, per-seed values, eligibility, rank."""
    seeds = sorted(long.seed.unique())
    wide = long.pivot_table(index=["scope", "step", "output"], columns="seed", values="wmse")
    wide.columns = [f"seed{s}" for s in wide.columns]
    wide = wide.reset_index()
    per_seed = wide[[f"seed{s}" for s in seeds]]
    wide["n_seeds"] = per_seed.notna().sum(axis=1)
    wide["mean"] = per_seed.mean(axis=1)
    wide["eligible"] = (wide.n_seeds == len(seeds)) & (wide.step > 0)
    warnings = [f"{r.scope} step {r.step} {r.output}: only {r.n_seeds}/{len(seeds)} seeds (not eligible)"
                for r in wide.itertuples() if r.n_seeds < len(seeds)]
    wide["_tie"] = list(zip(wide["mean"], wide.step, wide.scope.map(SCOPE_ORDER), wide.output.map(OUTPUT_ORDER)))
    wide = wide.sort_values("_tie").drop(columns="_tie").reset_index(drop=True)
    wide["rank"] = pd.NA
    elig = wide.index[wide.eligible]
    wide.loc[elig, "rank"] = range(1, len(elig) + 1)
    return wide, warnings


def references(long: pd.DataFrame) -> dict:
    """Per-seed and mean: frozen STACK (step 0, diff), query only, additive (constant over steps)."""
    ref = long[(long.step == 0) & (long.output == "diff")].groupby("seed").agg(
        frozen_diff=("wmse", "first"), query=("wmse_query", "first"), additive=("wmse_additive", "first"))
    return {"by_seed": ref.round(6).to_dict("index"), "mean": ref.mean().round(6).to_dict()}


def choose(cands: pd.DataFrame, long: pd.DataFrame) -> dict:
    best = cands[cands.eligible].iloc[0]
    seeds = sorted(long.seed.unique())
    max_step = int(long.step.max())
    same = long[(long.scope == best.scope) & (long.output == best.output)]
    per_seed_best = same.loc[same.groupby("seed")["wmse"].idxmin(), ["seed", "step", "wmse"]]
    return {"scope": best.scope, "step": int(best.step), "output": best.output, "mean_val_wmse": float(best["mean"]),
            "per_seed": {int(s): float(best[f"seed{s}"]) for s in seeds},
            "at_grid_edge": int(best.step) == max_step,
            "runner_up": cands[cands.eligible].iloc[1][["scope", "step", "output", "mean"]].to_dict(),
            "per_seed_best_step_for_this_scope_output": {int(r.seed): int(r.step) for r in per_seed_best.itertuples()}}


def markdown(cands, chosen, refs, problems, warnings, runs, long) -> str:
    seeds = sorted(long.seed.unique())
    ref = refs["mean"]
    seed_cols = " | ".join(f"seed {s}" for s in seeds)
    lines = [
        "# Fine-tuning selection (S-gene validation sweep, item 9)",
        "",
        f"Generated by `compositional/scripts/select_finetune.py` on {time.strftime('%Y-%m-%d %H:%M')}. "
        "Do not edit by hand; re-run the script.",
        "",
        "## In short",
        "",
        f"- **Chosen (proposal, needs Reet's approval before PROTOCOL.md):** scope **{chosen['scope']}**, "
        f"stop at step **{chosen['step']}**, output **{chosen['output']}**: mean validation wMSE "
        f"**{chosen['mean_val_wmse']:.4f}**.",
        f"- For comparison (same validation pairs, mean over seeds): frozen STACK {ref['frozen_diff']:.4f}, "
        f"query only {ref['query']:.4f}, additive {ref['additive']:.4f}.",
        f"- Fine-tuning lowers STACK's error by {100 * (1 - chosen['mean_val_wmse'] / ref['frozen_diff']):.0f}% "
        f"against frozen STACK, but stays {chosen['mean_val_wmse'] / ref['additive']:.1f}× the additive baseline's error.",
    ]
    if chosen["at_grid_edge"]:
        lines.append(f"- **Caveat:** the chosen step is the last one tried ({chosen['step']}), so the curve may "
                     "still have been improving; a longer schedule was not tried.")
    if problems:
        lines.append("- **Problems found (see below): the choice should not be used until they are resolved.**")
    lines += [
        "",
        "## Technical details",
        "",
        "- Score per candidate = median wMSE over the seed's validation pairs (HVG panel, halves truth), "
        "averaged over the two prompt orders, then averaged over the seeds.",
        "- Rule: lowest mean; exact ties go to fewer steps, then final_block, then diff (PROTOCOL.md, "
        "STEP8_PLAN.md). Step 0 = frozen STACK, reported, not eligible.",
        f"- Runs read: {len(runs)} ({', '.join(sorted(runs))}).",
        f"- Training / validation pairs per seed: "
        + ", ".join(f"seed {s}: {int(long[long.seed == s].n_train_pairs.iloc[0])} / "
                    f"{int(long[long.seed == s].n_val_pairs.iloc[0])}" for s in seeds) + ".",
        f"- Runner-up: {chosen['runner_up']['scope']} step {chosen['runner_up']['step']} "
        f"{chosen['runner_up']['output']} ({chosen['runner_up']['mean']:.4f}).",
        "- Best step per seed for the chosen scope and output: "
        + ", ".join(f"seed {s}: {st}" for s, st in chosen["per_seed_best_step_for_this_scope_output"].items()) + ".",
        "- Checks: " + ("all runs share the recipe; step 0 matches across scopes." if not problems
                        else "; ".join(problems)),
    ]
    if warnings:
        lines.append("- Warnings: " + "; ".join(warnings))
    lines += ["", "### All candidates (mean validation wMSE; lower is better)", "",
              f"| rank | scope | step | output | mean | {seed_cols} |",
              "|---|---|---|---|---|" + "---|" * len(seeds)]
    for r in cands.itertuples():
        vals = " | ".join(f"{getattr(r, f'seed{s}'):.4f}" for s in seeds)
        rank = "—" if pd.isna(r.rank) else str(r.rank)
        lines.append(f"| {rank} | {r.scope} | {r.step} | {r.output} | {r.mean:.4f} | {vals} |")
    lines += ["", "### References per seed (validation pairs)", "",
              "| seed | frozen STACK (diff) | query only | additive |", "|---|---|---|---|"]
    for s, v in refs["by_seed"].items():
        lines.append(f"| {s} | {v['frozen_diff']:.4f} | {v['query']:.4f} | {v['additive']:.4f} |")
    lines.append(f"| mean | {ref['frozen_diff']:.4f} | {ref['query']:.4f} | {ref['additive']:.4f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--sweep", type=Path, default=SWEEP)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()

    long, runs = read_sweep(args.sweep)
    problems = check_runs(long, runs)
    cands, warnings = candidates(long)
    refs = references(long)
    chosen = choose(cands, long)

    args.out.mkdir(parents=True, exist_ok=True)
    cands.to_csv(args.out / "candidates.csv", index=False)
    long.to_csv(args.out / "per_seed.csv", index=False)
    record = {"chosen": chosen, "references": refs, "problems": problems, "warnings": warnings,
              "rule": "lowest mean over seeds of median val wMSE (HVG, halves, mean of both orders); exact ties -> "
                      "fewer steps, final_block, diff; step 0 not eligible",
              "inputs": sorted(str((args.sweep / n).relative_to(ROOT)) if args.sweep.is_relative_to(ROOT)
                               else str(args.sweep / n) for n in runs),
              "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "proposal; not yet in PROTOCOL.md"}
    (args.out / "selection.json").write_text(json.dumps(record, indent=1, default=str))
    md = markdown(cands, chosen, refs, problems, warnings, runs, long)
    (args.out / "SELECTION.md").write_text(md)
    print(md)
    print(f"written: {args.out}/{{candidates.csv, per_seed.csv, selection.json, SELECTION.md}}")
    if problems:
        raise SystemExit("problems found: " + "; ".join(problems))


if __name__ == "__main__":
    main()
