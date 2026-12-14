import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mlp_predict import build, check_features, load_features, predict, save_predictions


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
        if np.isfinite(val) and val < best:
            best, best_epoch, wait = val, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is None:
        raise RuntimeError(f"no finite validation loss for {cfg}")
    model.load_state_dict(best_state)
    model.eval()
    return model, best, best_epoch, curve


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
    if min(args.max_epochs, args.patience, args.batch) < 1:
        p.error("--max-epochs, --patience and --batch must be positive")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    tr = load_features(args.features / "features_train.npz")
    va = load_features(args.features / "features_val.npz")
    for f, stage in ((tr, "train"), (va, "val")):
        if json.loads(str(f["settings"]))["stage"] != stage:
            raise ValueError(f"features_{stage}.npz holds another stage")
    check_features(tr, "train", need_delta=True)
    check_features(va, "val", embed_dim=tr["embed"].shape[1], panel=tr["panel"], need_delta=True)
    if set(tr["genes"].tolist()) & set(va["genes"].tolist()):
        raise ValueError("train and val genes overlap")

    mu, sd = tr["embed"].mean(0), tr["embed"].std(0) + 1e-6
    x_tr = torch.tensor((tr["embed"] - mu) / sd, dtype=torch.float32, device=device)
    x_va = torch.tensor((va["embed"] - mu) / sd, dtype=torch.float32, device=device)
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

    delta_hat = predict(model, mu, sd, va, device)
    save_predictions(args.out / "predictions_mlp_val.npz", va, va["query"][None] + delta_hat,
                     {"model": "frozen STACK embeddings + MLP", "profile": "query + predicted HCT116 change",
                      "selected": cfg, "val_mse": val, "stage": "val"})
    print(json.dumps({k: v for k, v in summary.items() if k != "grid"}), flush=True)


if __name__ == "__main__":
    main()
