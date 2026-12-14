#!/bin/bash
cd /home/claude/new-machine-learning
export BENCH_DATA=/home/claude/gdata/x OMP_NUM_THREADS=1
until grep -q "=== done" /home/claude/run_cbx.log; do sleep 10; done
CLF=electricity,MagicTelescope,house_16H,pol,credit,eye_movements,california
for v in B2 B3 B4 B5 B6 B7; do
  if [ $v = B7 ]; then D="--datasets $CLF"; else D=""; fi
  echo "=== $v $(date -u +%H:%M:%S)"
  python3 -m benchmark.run --algos experiments.cbx_variants:$v $D --jobs 4 --out results/round5_cbx/$v.jsonl 2>&1 | grep -i "finished" | tail -1
done
echo "=== done $(date -u +%H:%M:%S)"
