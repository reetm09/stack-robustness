import argparse
import json
import time
from pathlib import Path

import anndata as ad
from cell_eval import MetricsEvaluator


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--real", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--de-pred", type=Path, default=None)
    p.add_argument("--de-real", type=Path, default=None)
    args = p.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        p.error(f"{args.out} is not empty")
    pred, real = ad.read_h5ad(args.pred), ad.read_h5ad(args.real)
    perts = sorted(set(pred.obs["perturbation"]) & set(real.obs["perturbation"]))
    if set(pred.obs["perturbation"]) != set(real.obs["perturbation"]) or list(pred.var_names) != list(real.var_names):
        raise ValueError("predicted and real AnnData differ in perturbations or genes")
    tic = time.time()
    evaluator = MetricsEvaluator(adata_pred=pred, adata_real=real, control_pert="control", pert_col="perturbation",
                                 de_pred=None if args.de_pred is None else str(args.de_pred),
                                 de_real=None if args.de_real is None else str(args.de_real),
                                 num_threads=args.threads, outdir=str(args.out))
    results, agg = evaluator.compute()
    results.write_csv(args.out / "results.csv")
    agg.write_csv(args.out / "agg_results.csv")
    info = {"pred": str(args.pred), "real": str(args.real), "perturbations": len(perts) - 1,
            "cell_eval": "0.6.6", "de_pred": str(args.de_pred), "de_real": str(args.de_real),
            "seconds": time.time() - tic}
    (args.out / "run.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info), flush=True)
    print(agg)


if __name__ == "__main__":
    main()
