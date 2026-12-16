#!/bin/bash
# Prepare every dataset the benchmark uses (docs/RUNBOOK.md). Run from anywhere; needs git, unzip and GitHub access
# to lhaochen118-ship-it/QuantizeMath and to this repository. Nothing secret is stored here.
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. Grinsztajn numeric benchmark (14 dev + 21 extra datasets): zips in QuantizeMath, branch claude/elegant-sagan-r990hq
if [ ! -d data/grinsztajn/clf_num ] || [ ! -d data/grinsztajn/reg_num ]; then
  mkdir -p data/grinsztajn
  rm -rf data/_quantizemath
  git clone --depth 1 --branch claude/elegant-sagan-r990hq \
    https://github.com/lhaochen118-ship-it/QuantizeMath.git data/_quantizemath
  for z in data/_quantizemath/data/*.zip; do unzip -oq "$z" -d data/grinsztajn; done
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
