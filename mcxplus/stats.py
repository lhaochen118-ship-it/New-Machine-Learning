"""Gates of docs/mcx_upgrade_plan.md.   python -m mcxplus.stats cheap|full"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

from benchmark import protocol as P

R = "benchmark/results"


def load(path, algo=None):
    out = {}
    for l in open(path):
        r = json.loads(l)
        if r.get("status") != "ok" or (algo and r["algorithm"] != algo):
            continue
        out[(r["dataset"], r["seed"])] = r
    return out


def used(r):
    e = r.get("extra", {})
    if "mono_lambda" in e:
        return e["mono_lambda"] > 0 and e.get("n_pseudo", 0) > 0
    return e.get("n_constrained", 0) > 0


def table(new, ref, datasets, seeds):
    rows = []
    for d in datasets:
        k = "test_" + P.MAIN[P.DATASETS[d][0]]
        ks = [(d, s) for s in seeds if (d, s) in new and (d, s) in ref]
        if not ks:
            continue
        a, b = np.mean([new[x][k] for x in ks]), np.mean([ref[x][k] for x in ks])
        rows.append((d, len(ks), a, b, (a - b) / abs(b), np.mean([used(new[x]) for x in ks])))
    return rows


def main(stage):
    base = load(f"{R}/baselines_v1.0.jsonl", "CatBoost")
    ega = load(f"{R}/new_algorithms/EGA.jsonl")
    mcx = load(f"{R}/new_algorithms/MCX.jsonl")
    if stage == "cheap":
        ds, seeds, files = ["houses", "diamonds", "california", "Bike_Sharing_Demand", "wine_quality"], [0, 1, 2], \
            sorted(glob.glob(f"{R}/mcx_upgrade/cheap_*.jsonl"))
    else:
        ds, seeds, files = list(P.DATASETS), P.SEEDS, sorted(glob.glob(f"{R}/mcx_upgrade/MCX-*.jsonl"))
    lines = []
    for f in files:
        name = os.path.basename(f)[:-6].split("_", 1)[-1].replace("-", "")
        new = load(f)
        if stage == "full":
        ref, refname = (ega, "EGA") if name == "MCXE" else (base, "CatBoost")
        rows = table(new, ref, ds, seeds)
        wins = sum(r[4] > 0 for r in rows)
        worst = min(r[4] for r in rows) if rows else float("nan")
        use = np.mean([used(v) for v in new.values()]) if new else 0
        vs_mcx = table(new, mcx, ds, seeds)
        lines.append(f"\n### {name} vs {refname}  ({sum(r[1] for r in rows)} lượt)\n")
        lines.append("| Bộ | n | " + name + " | " + refname + " | Δ tương đối | ràng buộc dùng | Δ vs MCX gốc |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for r, m in zip(rows, vs_mcx):
            lines.append(f"| {r[0]} | {r[1]} | {r[2]:.4f} | {r[3]:.4f} | {100*r[4]:+.3f}% | {100*r[5]:.0f}% | {100*m[4]:+.3f}% |")
        if stage == "cheap":
            c1 = wins >= 4 and worst >= -0.002
            c2 = use >= 0.5
            lines.append(f"\nThắng {wins}/{len(rows)}, tệ nhất {100*worst:+.3f}%, ràng buộc dùng {100*use:.0f}% → "
                         f"C1 {'ĐẠT' if c1 else 'TRƯỢT'}, C2 {'ĐẠT' if c2 else 'TRƯỢT'}")
        else:
            d_ = np.array([r[4] for r in rows])
            p = wilcoxon(d_, alternative="greater").pvalue if np.any(d_ != 0) else 1.0
            g3 = sum(r[4] > 0 for r in rows if r[0] not in ("eye_movements", "wine_quality"))
            lines.append(f"\nG1 thắng {wins}/{len(rows)}, Wilcoxon p = {p:.3f} → {'ĐẠT' if wins >= 9 and p < .05 else 'TRƯỢT'}; "
                         f"G2 dùng {100*use:.0f}% → {'ĐẠT' if use >= .5 else 'TRƯỢT'}; G3 {g3}/12 → {'ĐẠT' if g3 >= 7 else 'TRƯỢT'}")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cheap")
