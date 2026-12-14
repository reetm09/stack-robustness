import argparse
import json
from pathlib import Path

import polars as pl
from scipy.stats import false_discovery_control


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shards", type=Path, nargs="+", required=True)
    p.add_argument("--expect", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists")
    schema = {"target": pl.Utf8, "feature": pl.Utf8}
    frame = pl.concat([pl.read_csv(s, schema_overrides=schema) for s in args.shards])
    targets = frame["target"].n_unique()
    if targets != args.expect:
        raise SystemExit(f"{targets} perturbations in shards, expected {args.expect}")
    if frame.select(pl.struct("target", "feature").is_duplicated().any()).item():
        raise SystemExit("duplicate perturbation-gene rows across shards")
    p_values = frame["p_value"].fill_null(1.0).fill_nan(1.0)
    frame = frame.with_columns(p_value=p_values, fdr=pl.Series(false_discovery_control(p_values.to_numpy(), method="bh")))
    tmp = args.out.with_name("." + args.out.name + ".partial")
    frame.write_csv(tmp)
    tmp.rename(args.out)
    print(json.dumps({"perturbations": targets, "rows": frame.height, "out": str(args.out)}))


if __name__ == "__main__":
    main()
