import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from stack_robustness.evaluation import EvalContext


def pearson_rows(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def load(path, perts, cols):
    with np.load(path, allow_pickle=False) as w:
        return pd.DataFrame(w["diff"], index=[str(g) for g in w["genes"]],
                            columns=[str(g) for g in w["panel"]]).loc[perts, cols]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--full", type=Path, required=True)
    p.add_argument("--real", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    F = args.full
    ctx = EvalContext.load(F / "eval/eval_val.npz")
    cols = ctx.panels["measured"]
    T = ctx.truth[cols]
    perts = list(T.index)
    with np.load(F / "mlp/features_val.npz", allow_pickle=False) as z:
        pool = pd.Series(z["control_profile"], index=cols)
        q = pd.Series(z["query"], index=cols)
    with np.load(F / "mlp/features_train.npz", allow_pickle=False) as z:
        mean_delta = pd.Series(z["delta"].mean(0), index=cols)
    preds = {"zeroshot": load(F / "zeroshot/predict_val/predictions_frozen.npz", perts, cols),
             "lora_10k": load(F / "lora_40k/predict_val/predictions_best.npz", perts, cols),
             "lora_40k": load(F / "lora_40k/predict_val/predictions_last.npz", perts, cols),
             "mlp": load(F / "mlp/predictions_mlp_val.npz", perts, cols)}
    true_delta = (T - pool).to_numpy()
    deltas = {n: (P - q).to_numpy() for n, P in preds.items()}
    deltas["mean_baseline"] = np.tile((mean_delta).to_numpy(), (len(perts), 1))

    real = ad.read_h5ad(args.real)
    real = real[:, cols]
    lab = real.obs["perturbation"].astype(str).to_numpy()
    rng = np.random.default_rng(0)
    half_a, half_b, n_cells = [], [], []
    X = real.X.tocsr()
    for g in perts:
        r = np.flatnonzero(lab == g)
        rng.shuffle(r)
        k = len(r) // 2
        half_a.append(np.asarray(X[r[:k]].mean(0)).ravel())
        half_b.append(np.asarray(X[r[k:2 * k]].mean(0)).ravel())
        n_cells.append(len(r))
    A = np.vstack(half_a) - pool.to_numpy()
    B = np.vstack(half_b) - pool.to_numpy()

    sc = pd.read_csv(F / "eval/score_val/scores_with_target.csv")
    nde = sc[sc.model == "mlp"].set_index("perturbation").loc[perts, "n_true_de"].to_numpy()
    groups = {"all": nde >= 0, "0 DE": nde == 0, ">=10 DE": nde >= 10, ">=50 DE": nde >= 50}

    out = {"perturbations": len(perts), "cells_per_perturbation_median": float(np.median(n_cells))}
    ceiling = pearson_rows(A, B)
    table = {}
    for name, mask in groups.items():
        row = {"n": int(mask.sum()), "split_half_ceiling": float(np.median(ceiling[mask]))}
        for n, D in deltas.items():
            row[n] = float(np.median(pearson_rows(D[mask], true_delta[mask])))
        table[name] = row
    out["pearson_delta_vs_pool_median"] = table

    col_index = {g: i for i, g in enumerate(cols)}
    tgt = [g for g in perts if g in col_index]
    ti = [col_index[g] for g in tgt]
    rows = [perts.index(g) for g in tgt]
    td = true_delta[rows, ti]
    kd = {"targets_in_panel": len(tgt), "truth_median_change": float(np.median(td)),
          "truth_share_down": float((td < 0).mean()),
          "truth_share_down_by_0.1": float((td < -0.1).mean())}
    for n, D in deltas.items():
        d = D[rows, ti]
        kd[n] = {"median_change": float(np.median(d)), "share_down": float((d < 0).mean())}
    out["knocked_down_gene"] = kd

    mlp_d = deltas["mlp"]
    out["mlp_vs_mean_training_delta"] = {
        "pearson_median": float(np.median(pearson_rows(mlp_d, deltas["mean_baseline"]))),
        "norm_ratio_mlp_over_mean_delta": float(np.median(np.linalg.norm(mlp_d, axis=1)) / np.linalg.norm(mean_delta)),
        "between_perturbation_sd_of_mlp_output_over_mean": float(mlp_d.std(0).mean() / np.abs(mlp_d.mean(0)).mean()),
    }
    out["mean_delta_norm"] = float(np.linalg.norm(mean_delta))
    out["true_delta_norm_median"] = float(np.median(np.linalg.norm(true_delta, axis=1)))
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
