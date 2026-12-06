import json
import sys

import numpy as np
import pandas as pd
from stack_robustness.genes import load_stack_genes, vocabulary_aliases

vocab_path, metadata_path, hgnc_path, out_path = sys.argv[1:5]

vocab = load_stack_genes(vocab_path)
metadata = pd.read_parquet(metadata_path)
names = metadata["gene_name"].astype(str).tolist()
aliases = vocabulary_aliases(names, metadata["ensembl_id"].astype(str).tolist(), vocab, hgnc_path)

position = {str(g).upper(): j for j, g in enumerate(vocab)}
columns = np.array([position.get(aliases.get(n, n).upper(), -1) for n in names])
measured = set(columns[columns >= 0].tolist())
panel = [g for j, g in enumerate(vocab) if j in measured]

with open(out_path, "w") as fh:
    fh.write("\n".join(panel) + "\n")

renamed = pd.DataFrame(sorted(aliases.items()), columns=["xatlas_symbol", "vocabulary_symbol"])
renamed.to_csv(out_path.replace(".txt", "_aliases.csv"), index=False)

summary = {
    "vocabulary_genes": len(vocab),
    "xatlas_genes": len(names),
    "aliases": len(aliases),
    "panel_genes": len(panel),
    "unmeasured_vocabulary_genes": [g for j, g in enumerate(vocab) if j not in measured],
}
with open(out_path.replace(".txt", "_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "unmeasured_vocabulary_genes"}))
