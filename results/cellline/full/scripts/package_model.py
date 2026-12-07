import argparse
import getpass
import hashlib
import json
import shutil
from pathlib import Path

import torch

BASE = "arcinstitute/Stack-Large-Aligned @ b09f085dac03d170b078a5c72f550ae93686e544 (bc_large_aligned.ckpt)"
STEPS = {"lora_10k": "adapter_best.pt", "lora_40k": "adapter.pt"}


def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from strings(k)
            yield from strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from strings(v)


def tensors(obj):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for k in sorted(obj):
            yield from tensors(obj[k])
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from tensors(v)


def same_weights(a, b):
    ta, tb = list(tensors(a)), list(tensors(b))
    return len(ta) == len(tb) and all(x.shape == y.shape and torch.equal(x, y) for x, y in zip(ta, tb))


def check_clean(obj, where, banned):
    bad = [s for s in strings(obj) if any(b in s for b in banned)]
    if bad:
        raise SystemExit(f"{where} still contains private paths: {bad[:3]}")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def results_lines(report, name):
    if report is None:
        return ["Test results: not included."]
    lines = [f"Test results ({report['with_target']['all']['perturbations']} held-out perturbations, "
             f"median per perturbation; {report['ranking_subset']}):", ""]
    for tag in ("with_target", "without_target"):
        for subset, block in report[tag].items():
            row = next(r for r in block["summary"] if r["index"] == name)
            core = ", ".join(f"{k} {row[k]:.3f}" for k in report["core_metrics"] if row.get(k) is not None)
            lines.append(f"- {tag}, {subset} ({block['perturbations']}): winner {block['winner']}; this model: {core}")
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--winner", required=True, choices=["lora_10k", "lora_40k", "mlp"])
    p.add_argument("--full", type=Path, required=True)
    p.add_argument("--scripts", type=Path, required=True)
    p.add_argument("--report", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error(f"{args.out} exists")
    banned = ["/home/", "/mnt/", getpass.getuser()]
    report = json.loads(args.report.read_text()) if args.report else None
    score_name = {"lora_10k": "lora", "lora_40k": "lora", "mlp": "mlp"}[args.winner]
    args.out.mkdir(parents=True)
    files = []

    if args.winner in STEPS:
        src = args.full / "lora_40k" / STEPS[args.winner]
        saved = torch.load(src, map_location="cpu", weights_only=True)
        settings = dict(saved["settings"])
        settings["base_checkpoint"] = BASE
        clean = {"adapters": saved["adapters"], "cls": saved["cls"], "settings": settings}
        check_clean(settings, src.name, banned)
        dst = args.out / f"stack_lora_{args.winner.split('_')[1]}_adapter.pt"
        torch.save(clean, dst)
        back = torch.load(dst, map_location="cpu", weights_only=True)
        if not same_weights({"a": saved["adapters"], "c": saved["cls"]}, {"a": back["adapters"], "c": back["cls"]}):
            raise SystemExit("adapter weights changed while packaging")
        files.append(dst)
        info = {k: settings[k] for k in ("format", "scope", "rank", "alpha", "adapt", "step", "source_line", "target_line")}
        info["targets"] = settings["targets"]
        info["base_checkpoint"] = BASE
        info["train_perturbations"] = len(settings["train_genes"])
        (args.out / "adapter_settings.json").write_text(json.dumps(info, indent=1) + "\n")
        files.append(args.out / "adapter_settings.json")
        usage = ["```python",
                 "from stack_cellline.artifact import load_finetuned",
                 f"model = load_finetuned(\"bc_large_aligned.ckpt\", \"{dst.name}\", device=\"cuda\")",
                 "```",
                 "`load_finetuned` is in the team's `stack_cellline` (branch `stephen` @ `7bfb8d0`). It loads the released",
                 "checkpoint, injects LoRA with the stored targets, rank and alpha, loads the adapters and f_CLS, and",
                 "returns the model frozen in eval mode. `base_checkpoint` inside the file names the Hugging Face",
                 "model and revision; pass your own local path to the checkpoint."]
        what = [f"STACK (Stack-Large-Aligned, 217.8 M parameters, frozen) + LoRA adapters fine-tuned on X-Atlas/Orion",
                f"HEK293T -> HCT116 knockdowns: step {settings['step']:,} of 40,000, rank 8, alpha 16 on cross-cell attention",
                "(layers 0-8 gene_attn.qkv/proj) and the decoder (output_mlp.0/.3), ~1.0 M trainable parameters;",
                "f_CLS frozen (stored unchanged). Loss: Stack's post-training loss (energy distance + NB reconstruction +",
                "sliced Wasserstein). The LoRA step was chosen on validation perturbations only."]
    else:
        src = args.full / "mlp" / "mlp.pt"
        saved = torch.load(src, map_location="cpu", weights_only=False)
        check_clean({k: v for k, v in saved.items() if k != "state_dict"}, src.name, banned)
        dst = args.out / "stack_frozen_mlp_head.pt"
        shutil.copy2(src, dst)
        if sha256(src) != sha256(dst):
            raise SystemExit("MLP file changed while copying")
        files.append(dst)
        for name in ("mlp_summary.json",):
            text = (args.full / "mlp" / name).read_text()
            if any(b in text for b in banned):
                raise SystemExit(f"{name} contains private paths")
            (args.out / name).write_text(text)
            files.append(args.out / name)
        for name in ("mlp_features.py", "mlp_predict.py"):
            text = (args.scripts / name).read_text()
            if any(b in text for b in banned):
                raise SystemExit(f"{name} contains private paths")
            (args.out / name).write_text(text)
            files.append(args.out / name)
        cfg = saved["config"]
        usage = ["```python",
                 "import torch",
                 "from mlp_predict import build",
                 f"saved = torch.load(\"{dst.name}\", map_location=\"cpu\", weights_only=False)",
                 "cfg = saved[\"config\"]",
                 "model = build(saved[\"embed_mean\"].shape[0], len(saved[\"panel\"]), cfg[\"width\"], cfg[\"depth\"], cfg[\"dropout\"])",
                 "model.load_state_dict(saved[\"state_dict\"]); model.eval()",
                 "x = (embedding_change - saved[\"embed_mean\"]) / saved[\"embed_std\"]",
                 "delta = model(torch.as_tensor(x, dtype=torch.float32))",
                 "```",
                 "Input: mean frozen-STACK embedding of a knockdown's HEK293T cells minus that of HEK293T controls",
                 "(`mlp_features.py`). Output: predicted mean HCT116 change on the genes in `saved[\"panel\"]`, on the",
                 "log1p(counts / total_counts x 1e4) scale; add it to an HCT116 control profile. `mlp_predict.py` runs this",
                 "end to end from a features file."]
        what = ["A head on frozen STACK (Stack-Large-Aligned, unchanged): an MLP mapping a knockdown's frozen-STACK",
                f"HEK293T embedding change (1,600-d) to its mean HCT116 expression change on {len(saved['panel']):,} genes.",
                f"Width {cfg['width']}, depth {cfg['depth']}, dropout {cfg['dropout']}, weight decay {cfg['weight_decay']},",
                "selected by validation MSE. STACK itself is not modified; you need the released checkpoint for the embeddings."]

    readme = ["# Study 1 winning model: " + args.winner, "",
              "Comparison: zero-shot STACK vs STACK + LoRA vs frozen STACK + MLP, predicting HCT116 knockdown responses",
              "from HEK293T on X-Atlas/Orion (70/15/15 split of knockdowns; 8,805 / 1,887 / 1,887).", "",
              "## What it is", "", *what, "",
              "## Base model", "", f"- {BASE}", "- arc-stack 0.1.3", "",
              "## Loading", "", *usage, "",
              "## Results", "", *results_lines(report, score_name), "",
              "## Caveats", "",
              "- Trained and selected for HEK293T -> HCT116 on X-Atlas/Orion only; other lines or datasets are untested.",
              "- Gene matching uses HGNC renaming (14,955 of STACK's 15,012 genes are measured in X-Atlas); the 57",
              "  unmeasured genes were never scored.",
              "- Scores use pseudobulk profiles and Stack's core metrics; most knockdowns have few or no DE genes.",
              "", "## Files", ""]
    for f in files:
        readme.append(f"- `{f.name}`  sha256 {sha256(f)}")
    readme_text = "\n".join(readme) + "\n"
    if any(b in readme_text for b in banned):
        raise SystemExit("README contains private paths")
    (args.out / "README.md").write_text(readme_text)
    print(json.dumps({"winner": args.winner, "out": str(args.out), "files": [f.name for f in files] + ["README.md"]}))


if __name__ == "__main__":
    main()
