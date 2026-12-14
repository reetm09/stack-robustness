import argparse
import json
from pathlib import Path

import pandas as pd
from stack_robustness.scoring import METRICS, relative_to_negative

MODELS = ["zeroshot", "lora", "mlp"]
BASELINES = ["mean_baseline", "control_baseline"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--min-de", type=int, default=10)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    pd.set_option("display.width", 250)
    scores = pd.read_csv(args.scores).set_index(["model", "perturbation"])
    cols = list(METRICS)
    report = {}
    for sub in ("all", f"de{args.min_de}"):
        tables = {}
        for name in MODELS + BASELINES:
            t = scores.loc[name]
            if sub != "all":
                t = t[t["n_true_de"] >= args.min_de]
            tables[name] = t[cols]
        median = pd.DataFrame({n: t.median() for n, t in tables.items()}).T
        gap = relative_to_negative(tables, "mean_baseline", "control_baseline")
        gap_median = pd.DataFrame({n: gap[n].median() for n in MODELS}).T
        n = len(tables[MODELS[0]])
        print(f"== {sub} ({n} perturbations): median per perturbation")
        print(median.round(4).to_string())
        print("-- gap closed (median): mean baseline as negative; control baseline for pearson_deltapert*")
        print(gap_median.round(3).to_string())
        report[sub] = {"perturbations": n, "median": median.round(5).to_dict(),
                       "gap_closed": gap_median.round(4).to_dict()}
    args.out.write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
