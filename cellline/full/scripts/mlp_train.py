import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

FORMAT = "stack-cellline-predictions/1"


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def build(d_in, d_out, width, depth, dropout):
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.GELU(), nn.Dropout(dropout)]
        d = width
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


def fit(x_tr, y_tr, x_va, y_va, cfg, max_epochs, patience, batch, seed, device):
    torch.manual_seed(seed)
    model = build(x_tr.shape[1], y_tr.shape[1], cfg["width"], cfg["depth"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, best_epoch, curve, wait = np.inf, None, 0, [], 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for idx in torch.randperm(len(x_tr), generator=gen).split(batch):
            idx = idx.to(device)
            loss = ((model(x_tr[idx]) - y_tr[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = ((model(x_va) - y_va) ** 2).mean().item()
        curve.append(val)
        if val < best:
            best, best_epoch, wait = val, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, best, best_epoch, curve


def save_predictions(path, feats, profile, settings):
    arrays = {"format": np.array(FORMAT), "settings": np.array(json.dumps(settings)),
              "genes": feats["genes"], "panel": feats["panel"],
              "raw": profile.astype(np.float32), "diff": profile.astype(np.float32),
              "query": feats["query"].astype(np.float32), "query_rows": feats["query_rows"]}
    np.savez_compressed(path, **arrays)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    tr, va = load(args.features / "features_train.npz"), load(args.features / "features_val.npz")
    te_path = args.features / "features_test.npz"
    te = load(te_path) if te_path.exists() else None
    if not (list(tr["panel"]) == list(va["panel"]) and (te is None or list(te["panel"]) == list(tr["panel"]))):
        raise ValueError("feature files have different panels")

    mu, sd = tr["embed"].mean(0), tr["embed"].std(0) + 1e-6
    def x_of(f):
        return torch.tensor((f["embed"] - mu) / sd, dtype=torch.float32, device=device)
    x_tr, x_va = x_of(tr), x_of(va)
    y_tr = torch.tensor(tr["delta"], dtype=torch.float32, device=device)
    y_va = torch.tensor(va["delta"], dtype=torch.float32, device=device)

    mean_effect = tr["delta"].mean(0)
    baselines = {"zero_change": float((va["delta"] ** 2).mean()),
                 "mean_training_effect": float(((va["delta"] - mean_effect) ** 2).mean())}

    grid = [dict(zip(("width", "depth", "dropout", "weight_decay", "lr"), v)) for v in
            itertools.product((256, 512), (1, 2), (0.0, 0.2, 0.5), (1e-2, 1e-1, 1.0), (1e-3,))]
    results, best = [], None
    tic = time.time()
    for cfg in grid:
        model, val, epoch, curve = fit(x_tr, y_tr, x_va, y_va, cfg, args.max_epochs, args.patience, args.batch,
                                       args.seed, device)
        results.append({**cfg, "val_mse": val, "best_epoch": epoch, "epochs_run": len(curve)})
        print(json.dumps(results[-1]), flush=True)
        if best is None or val < best[1]:
            best = (cfg, val, model, epoch)
    cfg, val, model, epoch = best

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"selected": cfg, "val_mse": val, "best_epoch": epoch, "baselines_val_mse": baselines,
               "train_genes": int(len(tr["genes"])), "val_genes": int(len(va["genes"])),
               "panel": int(len(tr["panel"])), "embed_dim": int(tr["embed"].shape[1]),
               "selection": "lowest validation MSE of the HCT116 change over the panel",
               "grid_seconds": time.time() - tic, "grid": results}
    (args.out / "mlp_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    torch.save({"state_dict": model.state_dict(), "config": cfg, "embed_mean": mu, "embed_std": sd,
                "panel": [str(g) for g in tr["panel"]]}, args.out / "mlp.pt")

    settings = {"model": "frozen STACK embeddings + MLP", "profile": "query + predicted HCT116 change",
                "selected": cfg, "val_mse": val}
    for name, feats in (("val", va), ("test", te)):
        if feats is None:
            continue
        with torch.no_grad():
            delta_hat = model(x_of(feats)).cpu().numpy()
        save_predictions(args.out / f"predictions_mlp_{name}.npz", feats, feats["query"][None] + delta_hat,
                         {**settings, "stage": name})
    print(json.dumps({k: v for k, v in summary.items() if k != "grid"}), flush=True)


if __name__ == "__main__":
    main()
