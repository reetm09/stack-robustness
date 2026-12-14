"""Rebuild EVALUATION.md and the LaTeX tables from every split's scores (step 5.5).

In short: run this after any experiment run, and the results page and the paper's LaTeX tables
update themselves. The page is organised by research question:
- **S-all** (Q1–Q3, all 131 pairs);
- **S-gene** (Q4–Q5, held-out genes; averaged over 5 seeds and broken down by how many of a pair's
  genes were seen in training);
- **S-gene validation** (used only to choose settings);
- **S-shared** (comparison with the team).

The main gene panel is the 2,000 most variable genes. The full STACK gene panel is in an appendix.
Every model is graded two ways: against half of each pair's cells (main) and against all of them
(robustness check). Models not run yet show "--".

    cd compositional
    python scripts/make_table.py

Technical details:
- Reads `results/compositional/<split>/scores.csv`. Missing splits show as "--".
- **Archive (reproducibility):** every run also copies the scores it read, EVALUATION.md and the
  tables (and HEADLINE.md when it matches these results) into `results/compositional/archive/<fingerprint>/`
  (`report.archive_snapshot`; MANIFEST.json
  records the date and git commit). To rebuild any earlier version:
  `python scripts/make_table.py --results ../results/compositional/archive/<fingerprint>/scores
  --markdown /tmp/EVALUATION.md --latex-dir /tmp/tables`.
- Each value is the median over held-out pairs of one metric on one panel and truth mode.
- S-gene: the mean over seeds of the per-seed medians, so each seed counts equally. Categories
  come from `splits/compositional/s_gene_seed{k}[_val]_conditions.csv` (column `category`).
- Writes `EVALUATION.md` and these LaTeX tables in `tables/`:

  | file | contents | label |
  |---|---|---|
  | `composition_results.tex` | S-gene test, seed mean, halves, HVG (main table) | `tab:composition_results` |
  | `composition_results_allcells.tex` | the same, graded on all cells | `tab:composition_results_allcells` |
  | `composition_results_sall.tex` | S-all, halves, HVG, with the prompt/query-only references | `tab:composition_results_sall` |
  | `composition_results_sgene_val.tex` | S-gene validation, seed mean, halves, HVG | `tab:composition_results_sgene_val` |
  | `composition_results_sshared.tex` | S-shared (team split), halves, HVG | `tab:composition_results_sshared` |
  | `composition_results_stackgenes.tex` | appendix: S-gene test, halves, full STACK gene panel | `tab:composition_results_stackgenes` |

- The all-cells tables add a "wMSE Δ (all − halves)" column.
"""

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from stack_compositional.report import (
    CATEGORIES, FINGERPRINT_PREFIX, archive_snapshot, GROUPS_PATH, LATEX_COLUMNS, MARKDOWN_COLUMNS, REFERENCE_ROWS, ROWS, TRANSFER_ROWS, UNRANKED_ROWS, latex_table,
    load_groups, markdown_table, results_fingerprint, seed_mean, stale_warning, summary, with_truth,
)

HERE = Path(__file__).resolve().parents[1]  # compositional/
REPO = HERE.parent
RESULTS = REPO / "results" / "compositional"
SPLITS_DIR = REPO / "splits" / "compositional"
MAIN, APPENDIX = "hvg2000", "stack_genes"
SEEDS = range(5)
# Frozen STACK in detail (S-all and S-shared): the other prompt order, and the raw output (D3: raw is
# reported next to diff). "A→B" = the pair as listed, A's cells are the prompt and B's the query.
STACK_DETAIL_ROWS = [("STACK frozen (B→A)", "stack_frozen_ba"), ("STACK frozen, raw output (A→B)", "stack_frozen_raw")]


def with_raw(rows: list) -> list:
    """`rows` with STACK_DETAIL_ROWS right after "STACK frozen (A→B)"."""
    i = [m for _, m in rows].index("stack_frozen")
    return rows[: i + 1] + STACK_DETAIL_ROWS + rows[i + 1:]


# Fine-tuned STACK in detail (S-gene test only; PROTOCOL output = "STACK fine-tuned", diff, A→B).
FT_DETAIL_ROWS = [("STACK fine-tuned (B→A)", "stack_finetuned_ba"),
                  ("STACK fine-tuned, mean of both orders", "stack_finetuned_both"),
                  ("STACK fine-tuned, raw output (A→B)", "stack_finetuned_raw")]


def with_ft(rows: list) -> list:
    """`rows` with FT_DETAIL_ROWS right after "STACK fine-tuned"."""
    i = [m for _, m in rows].index("stack_finetuned")
    return rows[: i + 1] + FT_DETAIL_ROWS + rows[i + 1:]


# Item 14 (S-all only): `weighted` built from STACK's own single-gene predictions instead of measured ones.
WSTACK_ROW = UNRANKED_ROWS[0]


def with_wstack(rows: list) -> list:
    """`rows` with WSTACK_ROW right after "Weighted prediction"."""
    i = [m for _, m in rows].index("weighted")
    return rows[: i + 1] + [WSTACK_ROW] + rows[i + 1:]


SALL_ROWS = with_wstack(with_raw(ROWS[:1] + TRANSFER_ROWS + ROWS[1:] + REFERENCE_ROWS))
MD_ROWS = ROWS + REFERENCE_ROWS
SSHARED_ROWS = with_raw(MD_ROWS)
SGENE_TEST_ROWS = with_ft(MD_ROWS)
EMPTY = pd.DataFrame(columns=["panel", "model", "perturbation", "metric", "value", "gap_closed", "truth"])
GROUP_TITLES = {"all": "All held-out pairs", "non-additive": "Non-additive pairs", "additive": "Additive pairs",
                "buffering/synergy": "Buffering/synergy pairs", "interaction": "Interaction pairs"}
MODES = [("halves", "graded against half of the cells (main)"), ("all", "graded against all cells (robustness)")]

INTRO = """# Experiment 2 — evaluation results

> Generated by `scripts/make_table.py` on {today}; do not edit by hand. Re-run it after every run.

## In short

Each row is a way of predicting what cells look like when **two** genes are perturbed at once.
Each number is the median over the held-out gene pairs (pairs no model trained on). The page is
organised by research question; each section names its split.

- **Pearson**: how closely the predicted changes in gene activity track the real ones
  (1 = perfect, 0 = no relationship). Higher is better.
- **MSE / wMSE**: the average size of the prediction error. wMSE weights the genes the
  perturbation changes most, so it focuses on what matters. Lower is better. **wMSE is the
  primary metric.**
- **Residual Pearson**: does the model predict the part of a pair's effect that is *not* just the
  sum of the two single effects (gene interaction)? Higher is better. The additive baseline
  predicts no interaction, so it has no score ("--").
- **Bold** = best model in its column (reference rows and "Weighted, STACK singles" are never bold). **--** = not run yet, or
  not applicable to this split (for example, ridge needs training pairs, and S-all has none).
- **Reference rows:**
  - *technical duplicate*: the other half of the real cells, the best score achievable given
    noise; exists only in halves mode;
  - *prompt only / query only*: just A's or just B's effect, the "replacement" and "preservation"
    references.

**Two ways of grading.**
1. **Halves (main):** graded against a random half of each pair's cells; the other half is the
   repeat experiment.
2. **All cells (robustness):** graded against every cell, so there is no duplicate ("n/a"). The
   last column shows how much wMSE changes.

**Pair groups.** Before any model was run, each pair was checked for whether "A's effect + B's
effect" matches the real double. The worst-fitting 25% are **non-additive**. These are split into
**buffering/synergy** (a stretched or shrunk sum fits) and **interaction** (no sum fits). These
tables matter most for our hypothesis.

**Gene panel.** The main tables use the 2,000 most variable genes, chosen from training and control
cells only. The appendix repeats the key tables on the full STACK gene panel (11,789 genes).

## Technical details

- Scores: `results/compositional/<split>/scores.csv`. Model names: {models}.
- Pearson = `pearson_deltactrl`; MSE = `mse`; wMSE = `wmse` (Miller et al. DE-weighted MSE);
  Residual Pearson = corr($\\hat r_{{AB}}$, $r_{{AB}}$) on the pair's top 100 DE genes, with
  $r_{{AB}} = \\delta_{{AB}} - (\\delta_A + \\delta_B)$ (see PLAN.md).
- S-gene: the mean over the 5 seeds of each seed's median over pairs; categories from
  `splits/compositional/s_gene_seed{{k}}[_val]_conditions.csv`.
- Pair groups: `{groups_path}` (SPLITS.md rule, cut {cut:.3f}). Over all 131 doubles: {group_counts}.
- Splits found: {found}. Missing: {missing}.
- {fp_prefix} `{fingerprint}` (hash of every `scores.csv`; HEADLINE.md records the one it was
  written for, and `make_table.py` warns when they differ).
"""


def read_scores(split: str) -> pd.DataFrame | None:
    path = RESULTS / split / "scores.csv"  # RESULTS may be replaced by --results
    return with_truth(pd.read_csv(path)) if path.exists() else None


def held_pairs(long: pd.DataFrame | None, panel: str) -> list:
    return [] if long is None else sorted(set(long.loc[long["panel"] == panel, "perturbation"]))


def categories(split: str) -> pd.Series:
    """pair → S-gene category, for the held-out pairs of this split file."""
    f = pd.read_csv(SPLITS_DIR / f"{split}_conditions.csv")
    held = f[f["split"].isin(["test", "val"])]
    return held.set_index("condition")["category"]


def table_for(longs: list, pair_lists: list, panel, columns, subset, truth, rows, groups) -> pd.DataFrame:
    """Seed-mean of per-split median tables (one split → just its table)."""
    tables = [summary(long if long is not None else EMPTY, panel, columns, subset, truth, rows=rows,
                      pairs=pairs, groups=groups)
              for long, pairs in zip(longs, pair_lists)]
    return seed_mean(tables)


def md_block(title, longs, pair_lists, panel, subset, truth, rows, groups) -> str:
    n = sum(len(subset_list(p, subset, groups)) for p in pair_lists)
    table = table_for(longs, pair_lists, panel, MARKDOWN_COLUMNS, subset, truth, rows, groups)
    extra = None
    if truth == "all":
        halves = table_for(longs, pair_lists, panel, MARKDOWN_COLUMNS, subset, "halves", rows, groups)
        extra = table["wMSE"] - halves["wMSE"]
    seeds = f", {len(longs)} seeds" if len(longs) > 1 else ""
    return (f"### {title} ({n} pairs{seeds}), {'halves' if truth == 'halves' else 'all cells'}\n\n"
            + markdown_table(table, extra=extra, extra_label="wMSE Δ (all − halves)",
                             refs_unavailable=truth == "all") + "\n")


def subset_list(pairs, subset, groups):
    from stack_compositional.report import subset_pairs
    return subset_pairs(pairs, subset, groups)


def main() -> None:
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--markdown", type=Path, default=HERE / "EVALUATION.md")
    parser.add_argument("--latex-dir", type=Path, default=HERE / "tables")
    parser.add_argument("--groups", type=Path, default=GROUPS_PATH)
    parser.add_argument("--headline", type=Path, default=HERE / "HEADLINE.md")
    parser.add_argument("--results", type=Path, default=RESULTS,
                        help="folder with <split>/scores.csv; e.g. results/compositional/archive/<fingerprint>/scores "
                             "to rebuild an earlier version (then also pass --markdown and --latex-dir)")
    parser.add_argument("--no-archive", action="store_true",
                        help="do not snapshot the scores and the generated files into results/compositional/archive/")
    args = parser.parse_args()
    RESULTS = args.results.resolve()
    rebuilding = RESULTS != (REPO / "results" / "compositional").resolve()

    groups = load_groups(args.groups)
    names = ["s_all", "s_shared"] + [f"s_gene_seed{k}{v}" for k in SEEDS for v in ("", "_val")]
    scores = {n: read_scores(n) for n in names}
    for n, s in scores.items():
        print(("read    " if s is not None else "missing ") + str(RESULTS / n / "scores.csv"))

    def pairs_of(n, panel=MAIN):
        return held_pairs(scores[n], panel)

    def gene_split(suffix: str, cat: str | None, panel=MAIN):
        """(longs, pair lists) for the 5 S-gene seeds, optionally one category only."""
        longs, lists = [], []
        for k in SEEDS:
            n = f"s_gene_seed{k}{suffix}"
            pairs = pairs_of(n, panel)
            if cat is not None:
                c = categories(n)
                pairs = [p for p in pairs if c.get(p) == cat]
            longs.append(scores[n])
            lists.append(pairs)
        return longs, lists

    groups_table = pd.read_csv(args.groups)
    fingerprint = results_fingerprint(RESULTS)
    found = [n for n, s in scores.items() if s is not None]
    parts = [INTRO.format(
        today=date.today().isoformat(),
        models=", ".join(f"{label} = `{model}`" for label, model in SALL_ROWS),
        groups_path=args.groups.relative_to(REPO) if args.groups.is_relative_to(REPO) else args.groups,
        cut=float(groups_table["cut"].iloc[0]), group_counts=groups.value_counts().to_dict(),
        found=", ".join(f"`{n}`" for n in found) or "none",
        missing=", ".join(f"`{n}`" for n in names if n not in found) or "none",
        fp_prefix=FINGERPRINT_PREFIX, fingerprint=fingerprint)]

    # Each split gets its own numbered section, a fact box, and tables whose titles repeat the
    # split name, so no table can be mistaken for another split's.
    def section(num, name, title, facts, in_short):
        rows = "\n".join(f"| {k} | {v} |" for k, v in facts)
        return (f"# {num}. {name} — {title}\n\n*In short:* {in_short}\n\n"
                f"| about this split | |\n|---|---|\n{rows}\n")

    def block(num_label, split_label, title, longs, lists, panel, subset, truth, rows):
        return md_block(f"{num_label} {split_label} · {title}", longs, lists, panel, subset, truth, rows, groups)

    ft_seeds = [k for k in SEEDS if scores[f"s_gene_seed{k}"] is not None
                and (scores[f"s_gene_seed{k}"]["model"] == "stack_finetuned").any()]
    ft_note = ("all 5 seeds" if len(ft_seeds) == len(SEEDS) else
               f"seeds {', '.join(map(str, ft_seeds)) or 'none'} only (the other seeds' runs did not finish), "
               "so its rows average fewer seeds than the other rows")
    n_gene = sum(len(pairs_of(f"s_gene_seed{k}")) for k in SEEDS)
    n_val = sum(len(pairs_of(f"s_gene_seed{k}_val")) for k in SEEDS)
    parts.append("## Contents\n\n"
                 "| section | split | question | pairs graded | trained on pairs? |\n|---|---|---|---|---|\n"
                 f"| [1](#1-s-all) | **S-all** | Q1–Q3: can frozen STACK combine two genes; how; does order matter | "
                 f"{len(pairs_of('s_all'))} (every pair) | no (only the 2 weights of `weighted` and `weighted_stack`, cross-fitted) |\n"
                 f"| [2](#2-s-gene-test) | **S-gene test** | Q4–Q5: does training help on pairs with unseen genes | "
                 f"{n_gene} over 5 seeds | yes, on that seed's training pairs |\n"
                 f"| [3](#3-s-gene-validation) | **S-gene validation** | choosing settings only (not a result) | "
                 f"{n_val} over 5 seeds | yes |\n"
                 f"| [4](#4-s-shared) | **S-shared** | comparison with the team's studies | "
                 f"{len(pairs_of('s_shared'))} (team's random pick) | yes |\n"
                 "| [5](#5-appendix) | all four | same tables on the full STACK gene panel | | |\n")

    # 1. S-all
    parts.append('<a id="1-s-all"></a>\n\n' + section(
        1, "S-all", "every pair, nothing trained (Q1–Q3)",
        [("pairs graded", f"all {len(pairs_of('s_all'))} doubles"), ("training pairs", "none"),
         ("fitted", "only the two weights of `weighted` and, separately, of `weighted_stack` (which combines "
                    "STACK's predicted single effects); each fold's on the other 4 folds"),
         ("not applicable", "ridge and fine-tuned STACK (they need training pairs)"),
         ("values", "median over pairs")],
        "can a model combine two single-gene effects without ever being trained on pairs?"))
    for i, (truth, heading) in enumerate(MODES):
        tag = f"1{'ab'[i]}."
        parts.append(f"## {tag} S-all, {heading}\n")
        for subset, title in GROUP_TITLES.items():
            parts.append(block(tag, "S-all", title, [scores["s_all"]], [pairs_of("s_all")], MAIN, subset, truth,
                               SALL_ROWS))

    # 2. S-gene test
    parts.append('<a id="2-s-gene-test"></a>\n\n' + section(
        2, "S-gene test", "held-out genes (Q4–Q5)",
        [("pairs graded", f"{n_gene} test pairs over 5 seeds (~11 hidden genes per seed)"),
         ("training pairs", "every pair without a hidden gene"),
         ("categories", "seen 2/2 · unseen 1/2 · unseen 2/2 = how many of the pair's genes appear in a training pair"),
         ("values", "mean over the 5 seeds of each seed's median over pairs"),
         ("fine-tuned STACK", ft_note)],
        "after training on some pairs, does a model predict pairs involving genes it never saw in a pair?"))
    for i, (truth, heading) in enumerate(MODES):
        tag = f"2{'ab'[i]}."
        parts.append(f"## {tag} S-gene test, {heading}\n")
        parts.append(block(tag, "S-gene test", "all test pairs", *gene_split("", None), MAIN, "all", truth, SGENE_TEST_ROWS))
        for cat in CATEGORIES:
            parts.append(block(tag, "S-gene test", f"category {cat}", *gene_split("", cat), MAIN, "all", truth,
                               SGENE_TEST_ROWS))
        parts.append(block(tag, "S-gene test", "non-additive pairs", *gene_split("", None), MAIN, "non-additive",
                           truth, SGENE_TEST_ROWS))

    # 3. S-gene validation
    parts.append('<a id="3-s-gene-validation"></a>\n\n' + section(
        3, "S-gene validation", "for choosing settings only",
        [("pairs graded", f"{n_val} validation pairs over 5 seeds, all from inside the training pairs"),
         ("use", "pick settings (e.g. fine-tuning) here; the test pairs in section 2 are used once, at the end"),
         ("values", "mean over the 5 seeds of each seed's median; halves mode only")],
        "a practice round built exactly like the test split. These numbers are not results."))
    parts.append("## 3a. S-gene validation, graded against half of the cells\n")
    parts.append(block("3a.", "S-gene validation", "all validation pairs", *gene_split("_val", None), MAIN, "all",
                       "halves", MD_ROWS))
    for cat in CATEGORIES:
        parts.append(block("3a.", "S-gene validation", f"category {cat}", *gene_split("_val", cat), MAIN, "all",
                           "halves", MD_ROWS))

    # 4. S-shared
    parts.append('<a id="4-s-shared"></a>\n\n' + section(
        4, "S-shared", "the team's split (reference)",
        [("pairs graded", f"{len(pairs_of('s_shared'))} test pairs picked at random by the team"),
         ("training pairs", "the other 105 doubles"),
         ("caveat", "only 6 non-additive pairs, too few to test our hypothesis"),
         ("values", "median over pairs")],
        "the same split as the other studies, so our numbers can be compared with theirs."))
    for i, (truth, heading) in enumerate(MODES):
        tag = f"4{'ab'[i]}."
        parts.append(f"## {tag} S-shared, {heading}\n")
        for subset in ("all", "non-additive"):
            parts.append(block(tag, "S-shared", GROUP_TITLES[subset], [scores["s_shared"]], [pairs_of("s_shared")],
                               MAIN, subset, truth, SSHARED_ROWS))

    # 5. Appendix
    parts.append('<a id="5-appendix"></a>\n\n# 5. Appendix — full STACK gene panel (11,789 genes)\n\n'
                 "*In short:* the same key tables computed on every gene STACK predicts, not just the "
                 "2,000 most variable. Most of these genes barely change, which makes the models look "
                 "more alike, especially on MSE. One subsection per split.\n")
    appendix = [
        ("5a.", "S-all", [("all held-out pairs", "all"), ("non-additive pairs", "non-additive")],
         lambda: ([scores["s_all"]], [pairs_of("s_all", APPENDIX)]), SALL_ROWS),
        ("5b.", "S-gene test", [("all test pairs", "all"), ("non-additive pairs", "non-additive")],
         lambda: gene_split("", None, APPENDIX), SGENE_TEST_ROWS),
        ("5c.", "S-gene validation", [("all validation pairs", "all")],
         lambda: gene_split("_val", None, APPENDIX), MD_ROWS),
        ("5d.", "S-shared", [("all held-out pairs", "all")],
         lambda: ([scores["s_shared"]], [pairs_of("s_shared", APPENDIX)]), SSHARED_ROWS),
    ]
    for tag, name, subsets, data, rows in appendix:
        parts.append(f"## {tag} {name}, full STACK gene panel\n")
        for truth, _ in MODES:
            if name == "S-gene validation" and truth == "all":
                continue
            for title, subset in subsets:
                parts.append(block(tag, f"{name} · STACK genes", title, *data(), APPENDIX, subset, truth, rows))

    args.markdown.write_text("\n".join(parts))
    print(f"wrote   {args.markdown}")

    # --- LaTeX -----------------------------------------------------------------------------------
    args.latex_dir.mkdir(parents=True, exist_ok=True)
    note_gene = "mean over 5 seeds of the per-seed median; 2,000 HVG panel."
    note_test = note_gene + ("" if len(ft_seeds) == len(SEEDS) else
                             f" Fine-tuned STACK: seeds {', '.join(map(str, ft_seeds))} only.")
    sall_rows = with_wstack(with_raw(ROWS[:1] + TRANSFER_ROWS + ROWS[1:]))
    latex = [
        ("composition_results.tex", table_for(*gene_split("", None), MAIN, LATEX_COLUMNS, "all", "halves", ROWS,
                                              groups), "halves", None, "S-gene test (held-out genes), " + note_test),
        ("composition_results_allcells.tex", table_for(*gene_split("", None), MAIN, LATEX_COLUMNS, "all", "all",
                                                       ROWS, groups), "all", None, "S-gene test, " + note_test),
        ("composition_results_sall.tex", table_for([scores["s_all"]], [pairs_of("s_all")], MAIN, LATEX_COLUMNS,
                                                   "all", "halves", sall_rows, groups),
         "halves", "tab:composition_results_sall",
         "S-all (all 131 pairs; no training pairs, so supervised rows are not applicable); 2,000 HVG panel."),
        ("composition_results_sgene_val.tex", table_for(*gene_split("_val", None), MAIN, LATEX_COLUMNS, "all",
                                                        "halves", ROWS, groups),
         "halves", "tab:composition_results_sgene_val",
         "S-gene validation (for choosing settings only), " + note_gene),
        ("composition_results_sshared.tex", table_for([scores["s_shared"]], [pairs_of("s_shared")], MAIN,
                                                      LATEX_COLUMNS, "all", "halves", with_raw(ROWS), groups),
         "halves", "tab:composition_results_sshared",
         "S-shared (the team's 26 random test pairs); 2,000 HVG panel."),
        ("composition_results_stackgenes.tex", table_for(*gene_split("", None, APPENDIX), APPENDIX, LATEX_COLUMNS,
                                                         "all", "halves", ROWS, groups),
         "halves", "tab:composition_results_stackgenes",
         "S-gene test, mean over 5 seeds; full STACK gene panel (11,789 genes)." + note_test[len(note_gene):]),
    ]
    for name, table, truth, label, note in latex:
        (args.latex_dir / name).write_text(latex_table(table, truth=truth, label=label, note=note))
        print(f"wrote   {args.latex_dir / name}")

    print(f"results fingerprint {fingerprint}")
    warning = None if rebuilding else stale_warning(args.headline, fingerprint)
    if not rebuilding and not args.no_archive:
        files = {"EVALUATION.md": args.markdown} | {f"tables/{name}": args.latex_dir / name for name, *_ in latex}
        if args.headline.exists() and not warning:  # HEADLINE.md is archived only when it matches these results
            files["HEADLINE.md"] = args.headline
        out = archive_snapshot(RESULTS, files, note="make_table.py")
        print(f"archived {out.relative_to(REPO)} ({', '.join(['scores'] + sorted(files))[:120]}...; rebuild with "
              f"--results {(out / 'scores').relative_to(REPO)})")
    if warning:
        print(warning)

if __name__ == "__main__":
    main()
