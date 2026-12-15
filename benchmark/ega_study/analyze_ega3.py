"""Gates of benchmark/ega_study/EGA3.md.   python -m benchmark.ega_study.analyze_ega3"""
import numpy as np
from scipy.stats import spearmanr

from benchmark import protocol as P
from benchmark.ega_study.analyze import NEW, R, compare, errs, rows, verdict

BIG = ["pol", "pol_reg", "Brazilian_houses", "elevators", "cpu_act"]
D16 = list(P.DATASETS) + ["pol_reg", "Brazilian_houses"]


def tie_ratio(ds):
    from benchmark.plugins.ega_plugin import seed_and_directions
    task, X, y, _ = P.load(ds)
    Xtr, ytr = P.split(task, X, y, 0)[:2]
    d, _ = seed_and_directions(Xtr, ytr, task, 0)
    j = int(np.argmax(np.abs(d["V"][:, 0])))
    return len(Xtr) / len(np.unique(Xtr[:, j]))


def main():
    base = [r for r in rows("benchmark/results/baselines_v1.0.jsonl") if r["algorithm"] == "CatBoost"]
    G = rows(f"{R}/ega3.jsonl")
    E = errs(G + rows(f"{R}/ega3_rest.jsonl") + rows(f"{NEW}/EGA.jsonl") + rows(f"{R}/extended.jsonl") + base)
    rel = {a: compare(E, a, "CatBoost", list(P.ALL))["rel"] for a in ["EGA", "EGA3", "EGA_RMIX", "EGA_DOM"]}
    out = ["# EGA-3: kết quả theo EGA3.md\n", "| bộ | EGA | EGA3 | EGA_RMIX | EGA_DOM |", "|---|---|---|---|---|"]
    for d in sorted(D16, key=lambda d: rel["EGA"].get(d, 0)):
        out.append(f"| {d} | " + " | ".join(f"{100 * rel[a][d]:+.2f}%" if d in rel[a] else "-" for a in rel) + " |")
    m1 = sum(E[("EGA", d)] < E[("EGA_RMIX", d)] for d in BIG)
    share = lambda a, d: rel[a][d] / rel["EGA"][d]
    dom = [share("EGA_DOM", d) for d in BIG[:3]]
    lex = [share("EGA3", d) for d in BIG[:3]]
    out += ["", f"- M1: EGA thắng EGA_RMIX {m1}/5 bộ lợi lớn → {verdict(m1 >= 4)}",
            f"- M2: phần lợi lấy lại trên pol, pol_reg, Brazilian_houses: DOM {np.round(dom, 2).tolist()}, "
            f"EGA3 {np.round(lex, 2).tolist()} → {verdict(max(dom) < .3 and min(lex) >= .7)}"]
    tr = {d: tie_ratio(d) for d in D16}
    gain = [(E[("EGA_DOM", d)] - E[("EGA", d)]) / E[("CatBoost", d)] for d in D16]
    rho, p = spearmanr([tr[d] for d in D16], gain)
    out.append(f"- M3: Spearman(tỉ lệ thế hòa, lợi EGA so với DOM) = {rho:.3f}, p = {p:.3f} → {verdict(rho > 0 and p < .05)}")
    g1, g2 = compare(E, "EGA3", "CatBoost", D16), compare(E, "EGA3", "EGA", D16)
    out.append(f"- G1: EGA3 thắng CatBoost {g1['wins']}/{g1['n']}, TB {100 * g1['mean']:+.2f}%, p = {g1['p']:.3f} → "
               f"{verdict(g1['wins'] >= 11 and g1['p'] < .05)}")
    out.append(f"- G2: trung vị EGA3 so với EGA {100 * g2['median']:+.2f}% (thắng {g2['wins']}/{g2['n']}) → "
               f"{verdict(g2['median'] <= 0)}")
    g3 = compare(E, "EGA3", "CatBoost", list(P.ALL))
    if g3["n"] == 35:
        out.append(f"- G3: 35 bộ, thắng CatBoost {g3['wins']}/35, TB {100 * g3['mean']:+.2f}%, p = {g3['p']:.4f} → "
                   f"{verdict(g3['wins'] >= 21 and g3['p'] < .01)}")
        e = compare(E, "EGA3", "EGA", list(P.ALL))
        out.append(f"- 35 bộ, EGA3 so với EGA: thắng {e['wins']}/35, trung vị {100 * e['median']:+.2f}%")
    open(f"{R}/EGA3_results.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
