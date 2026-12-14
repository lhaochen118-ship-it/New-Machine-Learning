#!/bin/bash
cd /home/claude/new-machine-learning
export BENCH_DATA=/home/claude/gdata/x OMP_NUM_THREADS=1
CLF=electricity,MagicTelescope,house_16H,pol,credit,eye_movements,california
for v in A0 A2 A3 A4 A5 A6 A7 A8 A1; do
  if [ $v = A7 ]; then D="--datasets $CLF"; else D=""; fi
  echo "=== $v $(date -u +%H:%M:%S)"
  python3 -m benchmark.run --algos experiments.cbx_variants:$v $D --jobs 4 --out results/round5_cbx/$v.jsonl 2>&1 | grep -i "finished\|error" | tail -2
done
echo "=== BLD $(date -u +%H:%M:%S)"
python3 -m benchmark.evaluate --algo benchmark.plugins.bld_plugin:BLD --jobs 4 > results/round5_cbx/bld_evaluate.log 2>&1
echo "=== done $(date -u +%H:%M:%S)"
