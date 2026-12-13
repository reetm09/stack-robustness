#!/usr/bin/env bash
# Download the full OpenProblems NeurIPS 2023 PBMC drug-perturbation data (3 donors, raw counts
# in raw.X, OpenProblems' reannotated cell types) into data/raw/openproblems/. Public S3 bucket,
# no credentials. Resumes a partial download; checks the final size against the server's.
#
#   bash scripts/fetch_openproblems.sh            # sc_counts_reannotated_with_counts.h5ad (3.3 GB)
#   bash scripts/fetch_openproblems.sh sc_counts.h5ad   # original annotation (13.3 GB)
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
NAME="${1:-sc_counts_reannotated_with_counts.h5ad}"
URL="https://openproblems-bio.s3.amazonaws.com/public/neurips-2023-competition/$NAME"
OUT="$REPO/data/raw/openproblems/$NAME"
mkdir -p "$(dirname "$OUT")"

expected=$(curl -sfI "$URL" | tr -d '\r' | awk 'tolower($1)=="content-length:" {print $2}')
if [[ -f "$OUT" && "$(stat -c %s "$OUT")" == "$expected" ]]; then
    echo "already complete: $OUT"
    exit 0
fi

echo "downloading $URL ($((expected / 1024 / 1024)) MiB) -> $OUT"
curl -fL --retry 10 --retry-delay 5 --retry-all-errors -C - -o "$OUT" "$URL"

actual=$(stat -c %s "$OUT")
if [[ "$actual" != "$expected" ]]; then
    echo "size mismatch: got $actual bytes, expected $expected" >&2
    exit 1
fi
echo "done: $OUT ($actual bytes)"
