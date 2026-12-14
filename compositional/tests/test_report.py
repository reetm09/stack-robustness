import numpy as np
import pandas as pd
import pytest

from stack_compositional.report import (
    LATEX_COLUMNS, MARKDOWN_COLUMNS, ROWS, latex_table, markdown_table, subset_pairs, summary,
)

PAIRS = ["A+B", "C+D", "X+Y", "Z+W"]
GROUPS = pd.Series({"A+B": "interaction", "C+D": "buffering/synergy", "X+Y": "additive", "Z+W": "additive"})
NON_ADDITIVE = ["A+B", "C+D"]


def long_table(rows):
    return pd.DataFrame(rows, columns=["panel", "model", "perturbation", "metric", "value"]).assign(gap_closed=np.nan)


@pytest.fixture
def scores():
    rows = []
    for i, p in enumerate(PAIRS):
        rows += [
            ("stack_genes", "additive", p, "pearson_deltactrl", 0.8 + 0.01 * i),
            ("stack_genes", "additive", p, "mse", 0.001),
            ("stack_genes", "stack_frozen", p, "pearson_deltactrl", 0.5),
            ("stack_genes", "stack_frozen", p, "mse", 0.002 if p in NON_ADDITIVE else 0.004),
            ("hvg2000", "additive", p, "pearson_deltactrl", 0.0),  # other panel must be ignored
        ]
    return long_table(rows)


def test_subsets_partition_the_pairs(scores):
    perts = scores["perturbation"]
    na, add = subset_pairs(perts, "non-additive", GROUPS), subset_pairs(perts, "additive", GROUPS)
    assert set(na) | set(add) == set(subset_pairs(perts, "all"))
    assert not set(na) & set(add)
    assert subset_pairs(perts, "interaction", GROUPS) == ["A+B"]
    assert subset_pairs(perts, "buffering/synergy", GROUPS) == ["C+D"]
    with pytest.raises(ValueError):
        subset_pairs(perts, "nope", GROUPS)
    with pytest.raises(ValueError):
        subset_pairs(perts, "additive")  # groups required


def test_summary_takes_medians_on_one_panel(scores):
    table = summary(scores, "stack_genes", LATEX_COLUMNS)
    assert table.loc["Additive baseline", "Pearson"] == pytest.approx(0.815)
    assert table.loc["STACK frozen (A→B)", "MSE"] == pytest.approx(0.003)
    assert np.isnan(table.loc["Ridge regression", "Pearson"])  # not run
    assert np.isnan(table.loc["Additive baseline", "Residual Pearson"])  # metric absent


def test_summary_restricts_to_subset(scores):
    table = summary(scores, "stack_genes", LATEX_COLUMNS, "non-additive", groups=GROUPS)
    assert table.loc["STACK frozen (A→B)", "MSE"] == pytest.approx(0.002)


def test_tables_mark_missing_and_best(scores):
    table = summary(scores, "stack_genes", MARKDOWN_COLUMNS)
    md = markdown_table(table)
    assert "| Ridge regression | -- | -- | -- | -- |" in md
    assert "**0.815**" in md  # highest Pearson
    assert "**0.00100**" in md  # lowest MSE
    tex = latex_table(summary(scores, "stack_genes", LATEX_COLUMNS))
    assert r"\label{tab:composition_results}" in tex
    assert r"\textbf{0.815}" in tex
    assert tex.count(r"\\") == 1 + len(ROWS)  # header + model rows


def test_empty_scores_give_all_dashes():
    empty = long_table([])
    tex = latex_table(summary(empty, "stack_genes", LATEX_COLUMNS))
    assert "textbf" not in tex
    assert tex.count("--") == len(ROWS) * len(LATEX_COLUMNS)


def test_summary_filters_by_truth_mode_and_reads_old_files_as_halves(scores):
    both = pd.concat([scores.assign(truth="halves"),
                      scores.assign(truth="all", value=scores["value"] + 1.0)], ignore_index=True)
    halves = summary(both, "stack_genes", LATEX_COLUMNS, truth="halves")
    allc = summary(both, "stack_genes", LATEX_COLUMNS, truth="all")
    assert allc.loc["Additive baseline", "Pearson"] == pytest.approx(halves.loc["Additive baseline", "Pearson"] + 1)
    legacy = summary(scores, "stack_genes", LATEX_COLUMNS)  # no truth column
    pd.testing.assert_frame_equal(legacy, halves)
    assert summary(scores, "stack_genes", LATEX_COLUMNS, truth="all").isna().all().all()


def test_reference_rows_show_na_only_when_unavailable(scores):
    from stack_compositional.report import REFERENCE_ROWS, ROWS
    rows = ROWS + REFERENCE_ROWS
    table = summary(scores, "stack_genes", MARKDOWN_COLUMNS, rows=rows)
    assert "| Technical duplicate (ref.) | -- |" in markdown_table(table)
    md = markdown_table(table, refs_unavailable=True)
    assert "| Technical duplicate (ref.) | n/a | n/a | n/a | n/a |" in md
    assert "| Ridge regression | -- |" in md  # ordinary rows keep "--"


def test_markdown_extra_column(scores):
    table = summary(scores, "stack_genes", MARKDOWN_COLUMNS)
    extra = pd.Series({"Additive baseline": -0.001})
    md = markdown_table(table, extra=extra, extra_label="wMSE Δ (all − halves)")
    assert "wMSE Δ (all − halves) |" in md.splitlines()[0]
    assert "| -0.0010 |" in md


def test_latex_label_depends_on_truth(scores):
    table = summary(scores, "stack_genes", LATEX_COLUMNS)
    assert r"\label{tab:composition_results}" in latex_table(table)
    assert r"\label{tab:composition_results_allcells}" in latex_table(table, truth="all")


# --- HEADLINE.md staleness check: only temporary files, never the real results ------------------

def _fake_results(root, value="0.1"):
    for split in ("s_a", "s_b"):
        d = root / split
        d.mkdir(parents=True, exist_ok=True)
        (d / "scores.csv").write_text(f"panel,model,perturbation,metric,value\nhvg2000,additive,A+B,wmse,{value}\n")
    return root


def test_fingerprint_changes_with_any_score(tmp_path):
    from stack_compositional.report import results_fingerprint
    res = _fake_results(tmp_path / "results")
    fp = results_fingerprint(res)
    assert fp == results_fingerprint(res) and len(fp) == 12  # stable
    _fake_results(res, value="0.2")  # rewrite the temporary copies only
    assert results_fingerprint(res) != fp


def test_stale_warning(tmp_path):
    from stack_compositional.report import FINGERPRINT_PREFIX, results_fingerprint, stale_warning
    res = _fake_results(tmp_path / "results")
    fp = results_fingerprint(res)
    headline = tmp_path / "HEADLINE.md"
    assert stale_warning(headline, fp) is None  # no file: no warning
    headline.write_text(f"# Headlines\n\n- {FINGERPRINT_PREFIX} `{fp}`\n")
    assert stale_warning(headline, fp) is None  # in sync
    _fake_results(res, value="0.3")
    warning = stale_warning(headline, results_fingerprint(res))
    assert warning and fp in warning and "Rewrite" in warning
    headline.write_text("# Headlines without a fingerprint\n")
    assert "(unknown)" in stale_warning(headline, fp)


def test_archive_snapshot_keeps_each_version(tmp_path):
    from stack_compositional.report import archive_snapshot, results_fingerprint

    (tmp_path / "s_all").mkdir()
    (tmp_path / "s_all" / "scores.csv").write_text("model,value\na,1\n")
    (tmp_path / "EVAL.md").write_text("v1")
    first = archive_snapshot(tmp_path, {"EVALUATION.md": tmp_path / "EVAL.md"}, note="one")
    assert first.name == results_fingerprint(tmp_path) == results_fingerprint(first / "scores")
    assert (first / "EVALUATION.md").read_text() == "v1"
    (tmp_path / "s_all" / "scores.csv").write_text("model,value\na,2\n")
    second = archive_snapshot(tmp_path, note="two")
    assert second != first and (first / "scores/s_all/scores.csv").read_text().endswith("a,1\n")
    assert sorted(p.name for p in (tmp_path / "archive").iterdir()) == sorted([first.name, second.name])
    assert results_fingerprint(tmp_path) == second.name  # the archive folder does not change the fingerprint


def test_latex_rows_render_arrows():
    import pandas as pd
    from stack_compositional.report import latex_table

    table = pd.DataFrame({"Pearson": [0.5], "MSE": [0.01], "wMSE": [0.02], "Residual Pearson": [0.1]},
                         index=["STACK frozen (A→B)"])
    assert r"STACK frozen (A$\to$B)" in latex_table(table) and "→" not in latex_table(table)


def test_unranked_rows_are_never_bold(scores):
    from stack_compositional.report import UNRANKED_ROWS
    # weighted_stack best in every column: it must still not be bolded, and the next-best row must be
    extra = [("stack_genes", "weighted_stack", p, m, v) for p in PAIRS
             for m, v in (("pearson_deltactrl", 0.99), ("mse", 1e-6))]
    both = pd.concat([scores, long_table(extra)], ignore_index=True)
    rows = ROWS[:1] + UNRANKED_ROWS + ROWS[1:]
    md = markdown_table(summary(both, "stack_genes", MARKDOWN_COLUMNS, rows=rows))
    line = next(l for l in md.splitlines() if l.startswith("| Weighted, STACK singles"))
    assert "**" not in line and "0.990" in line
    assert "**" in next(l for l in md.splitlines() if l.startswith("| Additive baseline"))
    tex = latex_table(summary(both, "stack_genes", LATEX_COLUMNS, rows=rows))
    line = next(l for l in tex.splitlines() if "Weighted, STACK singles" in l)
    assert r"\textbf" not in line
