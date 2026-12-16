#!/bin/bash
# Prepare every dataset the benchmark uses (docs/RUNBOOK.md). Run from anywhere; needs git, unzip and GitHub access
# to this repository. Nothing secret is stored here.
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. Grinsztajn numeric benchmark (14 dev + 21 extra datasets): zips stored in this repository, datasets/grinsztajn_num/
#    (moved here from the QuantizeMath repository on 2026-12-16). clf_num.zip is split into parts (<100 MB each).
if [ ! -d data/grinsztajn/clf_num ] || [ ! -d data/grinsztajn/reg_num ]; then
  mkdir -p data/grinsztajn
  (cd datasets/grinsztajn_num && sha256sum -c --quiet SHA256SUMS)
  cat datasets/grinsztajn_num/clf_num.zip.part* > data/clf_num.zip
  echo "6ffcbb2c5cbb00f82f8db729845450db99837bbea9dbf975d1b0de63f7fedf50  data/clf_num.zip" | sha256sum -c --quiet
  unzip -oq data/clf_num.zip -d data/grinsztajn && rm data/clf_num.zip
  unzip -oq datasets/grinsztajn_num/reg_num.zip -d data/grinsztajn
fi

# 2. BeyondArena + Grinsztajn categorical (round 11, multiclass): tabular_data/ on the main branch of this repository
if [ ! -d tabular_data ] && [ ! -d ../nml-main/tabular_data ]; then
  git fetch origin main
  git worktree add --detach ../nml-main origin/main
fi

pip install -q -r requirements.txt
export BENCH_DATA="$PWD/data/grinsztajn"
python -m benchmark.audit
python - <<'PY'
from benchmark import protocol as P
P.verify_data(list(P.ALL))
print("Grinsztajn numeric: OK,", len(P.ALL), "datasets (SHA-256 checked)")
from benchmark import beyond
print("tabular_data:", beyond.TAB)
PY
echo "Done. Before running: export BENCH_DATA=$PWD/data/grinsztajn"
