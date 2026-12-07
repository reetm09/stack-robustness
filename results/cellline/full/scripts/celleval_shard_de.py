import argparse
import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
from pdex import parallel_differential_expression

CONTROL = "control"
KEY = "perturbation"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adata", type=Path, required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--n-shards", type=int, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists")
    tic = time.time()
    backed = ad.read_h5ad(args.adata, backed="r")
    labels = backed.obs[KEY].astype(str).to_numpy()
    perts = sorted(set(labels) - {CONTROL})
    if args.only:
        perts = [g for g in perts if g in set(args.only)]
    shard = perts[args.shard::args.n_shards]
    rows = np.flatnonzero(np.isin(labels, shard + [CONTROL]))
    sub = backed[rows].to_memory()
    sub.obs[KEY] = sub.obs[KEY].astype(str).astype("category")
    frame = parallel_differential_expression(adata=sub, reference=CONTROL, groupby_key=KEY,
                                             num_workers=args.workers, batch_size=100, metric="wilcoxon",
                                             is_log1p=True, as_polars=True)
    tmp = args.out.with_name("." + args.out.name + ".partial")
    frame.write_csv(tmp)
    tmp.rename(args.out)
    print(json.dumps({"shard": args.shard, "perturbations": len(shard), "cells": int(len(rows)),
                      "rows": frame.height, "seconds": round(time.time() - tic, 1)}), flush=True)


if __name__ == "__main__":
    main()
