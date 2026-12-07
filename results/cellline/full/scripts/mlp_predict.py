import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

FORMAT = "stack-cellline-predictions/1"


def build(d_in, d_out, width, depth, dropout):
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.GELU(), nn.Dropout(dropout)]
        d = width
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


def load_features(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def check_features(f, name, embed_dim=None, panel=None, need_delta=False):
    n, p = len(f["genes"]), len(f["panel"])
    if n == 0:
        raise ValueError(f"{name}: no genes")
    if len(set(f["genes"].tolist())) != n:
        raise ValueError(f"{name}: duplicate genes")
    if f["embed"].ndim != 2 or f["embed"].shape[0] != n:
        raise ValueError(f"{name}: embed shape {f['embed'].shape}, expected ({n}, d)")
    if embed_dim is not None and f["embed"].shape[1] != embed_dim:
        raise ValueError(f"{name}: embed dim {f['embed'].shape[1]}, expected {embed_dim}")
    if f["query"].shape != (p,):
        raise ValueError(f"{name}: query shape {f['query'].shape}, expected ({p},)")
    if panel is not None and list(f["panel"]) != list(panel):
        raise ValueError(f"{name}: panel differs")
    if need_delta and f["delta"].shape != (n, p):
        raise ValueError(f"{name}: delta shape {f['delta'].shape}, expected ({n}, {p})")
    for key in ("embed", "query") + (("delta",) if need_delta else ()):
        if not np.isfinite(f[key]).all():
            raise ValueError(f"{name}: non-finite values in {key}")


def save_predictions(path, feats, profile, settings):
    arrays = {"format": np.array(FORMAT), "settings": np.array(json.dumps(settings)),
              "genes": feats["genes"], "panel": feats["panel"],
              "raw": profile.astype(np.float32), "diff": profile.astype(np.float32),
              "query": feats["query"].astype(np.float32), "query_rows": feats["query_rows"]}
    np.savez_compressed(path, **arrays)


def predict(model, mu, sd, feats, device):
    x = torch.tensor((feats["embed"] - mu) / sd, dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        return model(x).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    saved = torch.load(args.model, map_location="cpu", weights_only=False)
    feats = load_features(args.features)
    stage = json.loads(str(feats["settings"]))["stage"]
    check_features(feats, args.features.name, embed_dim=len(saved["embed_mean"]), panel=saved["panel"])
    cfg = saved["config"]
    model = build(len(saved["embed_mean"]), len(saved["panel"]), cfg["width"], cfg["depth"], cfg["dropout"])
    model.load_state_dict(saved["state_dict"])
    model.to(device)
    delta_hat = predict(model, saved["embed_mean"], saved["embed_std"], feats, device)
    settings = {"model": "frozen STACK embeddings + MLP", "profile": "query + predicted HCT116 change",
                "selected": cfg, "stage": stage}
    save_predictions(args.out, feats, feats["query"][None] + delta_hat, settings)
    print(json.dumps({"stage": stage, "genes": int(len(feats["genes"])), "out": str(args.out)}))


if __name__ == "__main__":
    main()
