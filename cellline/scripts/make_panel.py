import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from stack_robustness.genes import load_stack_genes, vocabulary_aliases

p = argparse.ArgumentParser()
p.add_argument("--vocab", type=Path, required=True)
p.add_argument("--gene-metadata", type=Path, required=True)
p.add_argument("--hgnc", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
args = p.parse_args()
if args.out.suffix != ".txt":
    p.error("--out must end in .txt")
aliases_path = args.out.with_name(args.out.stem + "_aliases.csv")
summary_path = args.out.with_name(args.out.stem + "_summary.json")
for path in (args.out, aliases_path, summary_path):
    if path.exists():
        p.error(f"{path} already exists")

vocab = load_stack_genes(args.vocab)
if len({str(g).upper() for g in vocab}) != len(vocab):
    raise SystemExit("vocabulary symbols are not unique after case folding")
metadata = pd.read_parquet(args.gene_metadata)
names = metadata["gene_name"].astype(str).tolist()
aliases = vocabulary_aliases(names, metadata["ensembl_id"].astype(str).tolist(), vocab, args.hgnc)

position = {str(g).upper(): j for j, g in enumerate(vocab)}
direct = {position[n.upper()] for n in names if n.upper() in position}
columns = np.array([position.get(aliases.get(n, n).upper(), -1) for n in names])
measured = set(columns[columns >= 0].tolist())
panel = [g for j, g in enumerate(vocab) if j in measured]

args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text("\n".join(panel) + "\n")
pd.DataFrame(sorted(aliases.items()), columns=["xatlas_symbol", "vocabulary_symbol"]).to_csv(aliases_path, index=False)
summary = {
    "vocabulary_genes": len(vocab),
    "xatlas_genes": len(names),
    "measured_without_aliases": len(direct),
    "aliases": len(aliases),
    "vocabulary_genes_added_by_aliases": len(measured - direct),
    "panel_genes": len(panel),
    "unmeasured_vocabulary_genes": [g for j, g in enumerate(vocab) if j not in measured],
}
summary_path.write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps({k: v for k, v in summary.items() if k != "unmeasured_vocabulary_genes"}))
