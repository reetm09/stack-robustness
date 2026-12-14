"""Build the Experiment 2 results table from a long scores table.

In short: every run writes one big table of scores (one row per model, gene pair and
metric). This module boils it down to the small summary table for the paper: one row per
model, one column per metric, each cell the median over the held-out gene pairs. Models
that have not been run yet show "--".

Technical details: the input is the long format written by
`stack_robustness.evaluation.EvalContext.score` (columns panel, model, perturbation,
metric, value, gap_closed) plus a `truth` column: "halves" (scored against the first half of
each pair's cells, team convention) or "all" (scored against all its cells). Files without
the column are read as "halves". Experiment 2 appends its own metric `residual_pearson` in the
same format. Values are medians over perturbations on one gene panel and one truth mode,
optionally restricted to a subset of pairs.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Experiment 2's additivity groups (agreed rule, SPLITS.md): written by
# scripts/make_additivity_groups.py; one row per double with group additive / buffering/synergy /
# interaction.
GROUPS_PATH = Path(__file__).resolve().parents[3] / "splits/compositional/additivity_groups.csv"

# For comparison only: Study 4's 9 "non-additive" test doubles (largest additive-baseline wMSE,
# stack_genes panel), copied from ttt/scripts/analyze_ttt.py so this study does not import ttt.
STUDY4_NON_ADDITIVE = [
    "DUSP9+SNAI1", "DUSP9+PRTG", "JUN+CEBPA", "AHR+FEV", "KLF1+COL2A1",
    "CBL+PTPN12", "BPGM+SAMD1", "MAP2K6+SPI1", "AHR+KLF1",
]

# (row label in the table, model name in scores.csv)
ROWS = [
    ("Additive baseline", "additive"),
    ("Weighted prediction", "weighted"),
    ("Ridge regression", "ridge"),
    ("STACK embedding + ridge", "stack_embed_ridge"),
    ("STACK frozen (A→B)", "stack_frozen"),
    ("STACK fine-tuned", "stack_finetuned"),
    ("STACK, mean of both orders", "stack_both"),
]
# Positive controls, shown in the Markdown tables as reference lines (they exist only in
# halves mode: with all cells used as truth there is no second half left to act as a duplicate).
REFERENCE_ROWS = [
    ("Technical duplicate (ref.)", "technical_duplicate"),
    ("Interpolated duplicate (ref.)", "interpolated_duplicate"),
]
# Direct-transfer references (S-all, Q1/Q2): the prompt's or the query's single effect alone. They
# exist in both truth modes and, like the duplicates, are not ranked.
TRANSFER_ROWS = [
    ("Prompt only (replacement ref.)", "prompt_only"),
    ("Query only (preservation ref.)", "query_only"),
]
# Diagnostic rows: shown but never bolded. `weighted_stack` (item 14, S-all) combines STACK's own
# predicted single effects; its weights fall to the grid floor, so it predicts close to zero change,
# and residual Pearson then rewards it on pairs that are less than additive, which says nothing about STACK.
UNRANKED_ROWS = [
    ("Weighted, STACK singles", "weighted_stack"),
]
TRUTH_MODES = ("halves", "all")
CATEGORIES = ("seen 2/2", "unseen 1/2", "unseen 2/2")  # S-gene test-pair categories (SPLITS.md)


@dataclass(frozen=True)
class Column:
    label: str  # header in the table
    metric: str  # metric name in scores.csv
    higher_is_better: bool
    fmt: str


LATEX_COLUMNS = [
    Column("Pearson", "pearson_deltactrl", True, "{:.3f}"),
    Column("MSE", "mse", False, "{:.5f}"),
    Column("wMSE", "wmse", False, "{:.4f}"),  # primary metric (Miller et al. DE-weighted MSE)
    Column("Residual Pearson", "residual_pearson", True, "{:.3f}"),
]
MARKDOWN_COLUMNS = list(LATEX_COLUMNS)

SUBSETS = ("all", "non-additive", "additive", "buffering/synergy", "interaction")


def load_groups(path=GROUPS_PATH) -> pd.Series:
    """pair -> additivity group, from splits/compositional/additivity_groups.csv."""
    return pd.read_csv(path, index_col="pair")["group"]


def subset_pairs(perturbations, subset: str, groups: pd.Series | None = None) -> list:
    """The held-out pairs in `subset`.

    "all", or one of the additivity groups ("additive", "buffering/synergy", "interaction"), or
    "non-additive" (= buffering/synergy + interaction). Groups other than "all" need `groups`.
    """
    perts = sorted(set(perturbations))
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}")
    if subset == "all":
        return perts
    if groups is None:
        raise ValueError("subset by additivity needs `groups` (see load_groups)")
    g = groups.reindex(perts)
    keep = g.ne("additive") & g.notna() if subset == "non-additive" else g.eq(subset)
    return [p for p, k in zip(perts, keep) if k]


def with_truth(long: pd.DataFrame) -> pd.DataFrame:
    """The long table with a `truth` column (files from before the column existed are "halves")."""
    return long if "truth" in long.columns else long.assign(truth="halves")


def summary(long: pd.DataFrame, panel: str, columns, subset: str = "all", truth: str = "halves",
            rows=ROWS, pairs=None, groups: pd.Series | None = None) -> pd.DataFrame:
    """Median value per (table row, column) over the pairs in `subset`; NaN where missing.

    `pairs` (optional) fixes the pair list, so tables in both truth modes cover the same pairs.
    """
    long = with_truth(long)
    sel = long[(long["panel"] == panel) & (long["truth"] == truth)]
    keep = subset_pairs(sel["perturbation"] if pairs is None else pairs, subset, groups)
    sel = sel[sel["perturbation"].isin(keep)]
    medians = sel.groupby(["model", "metric"])["value"].median()
    table = pd.DataFrame(index=[label for label, _ in rows], columns=[c.label for c in columns], dtype=float)
    for label, model in rows:
        for c in columns:
            table.loc[label, c.label] = medians.get((model, c.metric), np.nan)
    return table


def seed_mean(tables) -> pd.DataFrame:
    """Cell-wise mean of several summary tables (one per seed), ignoring missing cells.

    S-gene results are the mean over seeds of each seed's median over pairs, so each seed counts
    equally however many pairs it holds out.
    """
    tables = list(tables)
    stack = np.stack([t.to_numpy(dtype=float) for t in tables])
    with np.errstate(all="ignore"):
        counts = (~np.isnan(stack)).sum(axis=0)
        mean = np.where(counts > 0, np.nansum(stack, axis=0) / np.maximum(counts, 1), np.nan)
    return pd.DataFrame(mean, index=tables[0].index, columns=tables[0].columns)


def _best(table: pd.DataFrame, columns) -> dict:
    """Row label of the best value in each column (ignoring missing values)."""
    best = {}
    for c in columns:
        values = table[c.label].dropna()
        if len(values):
            best[c.label] = values.idxmax() if c.higher_is_better else values.idxmin()
    return best


def _cells(table: pd.DataFrame, columns, bold, not_ranked=(), unavailable=()) -> dict:
    best = _best(table.drop(index=[r for r in not_ranked if r in table.index]), columns)
    out = {}
    for row in table.index:
        out[row] = []
        for c in columns:
            v = table.loc[row, c.label]
            text = ("n/a" if row in unavailable else "--") if pd.isna(v) else c.fmt.format(v)
            if best.get(c.label) == row:
                text = bold(text)
            out[row].append(text)
    return out


def latex_table(table: pd.DataFrame, columns=LATEX_COLUMNS, truth: str = "halves", label: str | None = None,
                note: str = "") -> str:
    """The paper's table (label tab:composition_results, or ..._allcells); best value per column in bold.

    `label` overrides the default label; `note` is added to the caption (e.g. which split).
    Reference rows (duplicates, prompt/query only) and UNRANKED_ROWS, if present, are not bolded.
    """
    refs = [lab for lab, _ in REFERENCE_ROWS + TRANSFER_ROWS + UNRANKED_ROWS]
    cells = _cells(table, columns, lambda t: rf"\textbf{{{t}}}", not_ranked=refs)
    label = label or "tab:composition_results" + ("" if truth == "halves" else "_allcells")
    truth_text = ("Scored against a random half of each pair's cells (the other half is the technical "
                  "duplicate)." if truth == "halves" else "Scored against all cells of each pair.")
    header = " & ".join(["Model"] + [c.label for c in columns]) + r" \\"
    body = "\n".join(f"        {row.replace('→', r'$\to$'):<22}& " + " & ".join(vals) + r" \\"
                     for row, vals in cells.items())
    return "\n".join([
        r"\begin{table}[t]",
        r"    \caption{Combinatorial perturbation prediction. Median over held-out double",
        r"    perturbations. Pearson: correlation of predicted and true change from control",
        r"    (higher is better). MSE: mean squared error; wMSE: MSE weighting each gene by how",
        r"    strongly the pair changes it (primary metric; lower is better). Residual Pearson:",
        r"    correlation of predicted and true non-additive component $r_{AB}$ on each pair's",
        r"    top 100 DE genes (higher is better; undefined for the additive baseline).",
        f"    {truth_text}{(' ' + note) if note else ''}}}",
        rf"    \label{{{label}}}",
        r"    \centering",
        r"    \begin{tabular}{l" + "c" * len(columns) + "}",
        r"        \toprule",
        "        " + header,
        r"        \midrule",
        body,
        r"        \bottomrule",
        r"    \end{tabular}",
        r"\end{table}",
        "",
    ])


def markdown_table(table: pd.DataFrame, columns=MARKDOWN_COLUMNS, extra: pd.Series | None = None,
                   extra_label: str = "", extra_fmt: str = "{:+.4f}", refs_unavailable: bool = False) -> str:
    """Markdown table; reference rows and UNRANKED_ROWS are never bolded.

    `refs_unavailable` (all-cells mode) prints "n/a" for the reference rows, which cannot exist
    there. `extra` adds one more column (e.g. the change in wMSE between truth modes), indexed by row.
    """
    refs = [label for label, _ in REFERENCE_ROWS]
    not_ranked = refs + [label for label, _ in TRANSFER_ROWS + UNRANKED_ROWS]
    cells = _cells(table, columns, lambda t: f"**{t}**", not_ranked=not_ranked,
                   unavailable=refs if refs_unavailable else ())
    if extra is not None:
        columns = list(columns) + [Column(extra_label, "", False, extra_fmt)]
        for row in cells:
            v = extra.get(row, np.nan)
            cells[row].append("--" if pd.isna(v) else extra_fmt.format(v))
    lines = ["| Model | " + " | ".join(c.label for c in columns) + " |",
             "|---|" + "---|" * len(columns)]
    lines += [f"| {row} | " + " | ".join(vals) + " |" for row, vals in cells.items()]
    return "\n".join(lines)


# --- keeping HEADLINE.md in sync with the results ------------------------------------------------
# HEADLINE.md is written by hand from EVALUATION.md. It records the fingerprint of the results it
# was written for; make_table.py warns when the current results have a different fingerprint.

FINGERPRINT_PREFIX = "results fingerprint:"


def results_fingerprint(results_dir) -> str:
    """Short hash of every `<results_dir>/*/scores.csv` (path and bytes); only reads the files."""
    import hashlib

    h = hashlib.sha256()
    for path in sorted(Path(results_dir).glob("*/scores.csv")):
        h.update(str(path.relative_to(results_dir)).encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


ARCHIVE_DIRNAME = "archive"


def archive_snapshot(results_dir, files: dict | None = None, note: str = "") -> Path:
    """Copy every `<results_dir>/*/scores.csv` to `<results_dir>/archive/<fingerprint>/scores/`.

    Each version of the results is kept under its fingerprint, so any earlier EVALUATION.md and
    LaTeX table can be rebuilt with `make_table.py --results <that folder>/scores`. The copies keep
    the same relative paths, so the snapshot's fingerprint equals the folder name. `files`
    (name -> path) are copied next to it (e.g. EVALUATION.md, tables/*.tex). A snapshot that already
    exists is not rewritten, except for `files`. Writes MANIFEST.json (date, git commit, splits, note).
    """
    import json
    import shutil
    import subprocess
    from datetime import datetime, timezone

    results_dir = Path(results_dir)
    fingerprint = results_fingerprint(results_dir)
    out = results_dir / ARCHIVE_DIRNAME / fingerprint
    scores = sorted(results_dir.glob("*/scores.csv"))
    if not (out / "scores").exists():
        for path in scores:
            target = out / "scores" / path.relative_to(results_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        assert results_fingerprint(out / "scores") == fingerprint, "archive copy does not match"
    for name, path in (files or {}).items():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    manifest = out / "MANIFEST.json"
    info = json.loads(manifest.read_text()) if manifest.exists() else {
        "fingerprint": fingerprint, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "splits": [p.parent.name for p in scores], "notes": []}
    try:
        commit = subprocess.run(["git", "-C", str(results_dir), "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(results_dir), "status", "--porcelain"], capture_output=True,
                                    text=True).stdout.strip())
    except OSError:
        commit, dirty = None, None
    info["notes"].append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": commit,
                          "uncommitted_changes": dirty, "note": note, "files": sorted(files or {})})
    manifest.write_text(json.dumps(info, indent=1))
    return out


def read_fingerprint(markdown_path) -> str | None:
    """The fingerprint recorded in a Markdown file (line containing "results fingerprint: `abc`")."""
    import re

    path = Path(markdown_path)
    if not path.exists():
        return None
    m = re.search(FINGERPRINT_PREFIX + r"\s*`([0-9a-f]+)`", path.read_text())
    return m.group(1) if m else None


def stale_warning(headline_path, current: str) -> str | None:
    """A warning when HEADLINE.md exists but was written for other results; None otherwise."""
    if not Path(headline_path).exists():
        return None
    recorded = read_fingerprint(headline_path)
    if recorded == current:
        return None
    return (f"WARNING: {Path(headline_path).name} was written for results {recorded or '(unknown)'}, "
            f"but the current results are {current}. Rewrite its interpretations and headlines.")
