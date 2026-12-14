"""Small-n study (docs/mcx_theory.md §4): CatBoost vs MCX-R on the same fitted models.
For every config the free CatBoost model and its rearranged version come from ONE fit, so the comparison is paired.
Each method picks its config on the validation main metric, as in v1.0. Usage:
  python -m mcxplus.nscale --n 500 --datasets houses,... --seeds 0,1,2 --out benchmark/results/mcx_upgrade/nscale_500.jsonl
"""
import argparse, json, os, warnings
import numpy as np
from benchmark import protocol as P
from mcxplus import plugins as M

warnings.filterwarnings("ignore")


def run(ds, seed, n):
    task, X, y, _ = P.load(ds)
    Xtr, ytr, Xva, yva, Xte, yte = P.split(task, X, y, seed)
    idx = np.random.RandomState(1000 + seed).permutation(len(Xtr))[:n]
    Xtr, ytr = np.asarray(Xtr)[idx], np.asarray(ytr)[idx]
    best = {}
    for k, cfg in enumerate(M.MCXRA.grid):
        m = M.MCXRA.make(cfg, task, seed).fit(Xtr, ytr)
        for name, mod in (("CatBoost", m.model_), ("MCX-R", m)):
            v = P.evaluate(task, mod, Xva, yva)[P.MAIN[task]]
            if name not in best or v > best[name][0]:
                best[name] = (v, k, mod, m.info_["n_constrained"] if name == "MCX-R" else 0)
    out = dict(dataset=ds, seed=seed, n=n, task=task)
    for name, (v, k, mod, nc) in best.items():
        out[name] = dict(val=v, cfg=k, test=P.evaluate(task, mod, Xte, yte)[P.MAIN[task]], n_constrained=nc)
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int); a.add_argument("--datasets"); a.add_argument("--seeds"); a.add_argument("--out")
    a = a.parse_args()
    done = set()
    if os.path.exists(a.out):
        done = {(r["dataset"], r["seed"]) for r in map(json.loads, open(a.out))}
    for ds in a.datasets.split(","):
        for s in map(int, a.seeds.split(",")):
            if (ds, s) in done:
                continue
            r = run(ds, s, a.n)
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(ds, s, r["CatBoost"]["test"], r["MCX-R"]["test"], r["MCX-R"]["n_constrained"], flush=True)
