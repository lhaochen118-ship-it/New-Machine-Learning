"""Gates of benchmark/ega_study/PREREG.md, computed from the stored runs. Writes results/RESULTS_raw.md.

    python -m benchmark.ega_study.diag        # D1 obliqueness index (seed 0), once
    python -m benchmark.ega_study.analyze
"""
import collections
import json
import os

import numpy as np
from scipy.stats import spearmanr, wilcoxon

from benchmark import protocol as P

R = "benchmark/ega_study/results"
NEW = "benchmark/results/new_algorithms"


def rows(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def errs(rs):
    """{(algorithm, dataset): mean error over seeds} for ok runs; error = 1 - accuracy or 1 - R2."""
    d = collections.defaultdict(list)
    for r in rs:
        if r.get("status") != "ok":
            continue
        m = "test_accuracy" if r["task"] == "clf" else "test_r2"
        d[(r["algorithm"], r["dataset"])].append(1 - r[m])
    return {k: float(np.mean(v)) for k, v in d.items() if len(v) == 5}


def compare(E, a, b, datasets):
    ds = [d for d in datasets if (a, d) in E and (b, d) in E]
    rel = np.array([(E[(a, d)] - E[(b, d)]) / E[(b, d)] for d in ds])
    wins = int((rel < 0).sum())
    p = float(wilcoxon(rel, alternative="less").pvalue) if len(ds) >= 5 and np.any(rel != 0) else float("nan")
    return dict(n=len(ds), wins=wins, mean=float(rel.mean()) if len(ds) else float("nan"),
                median=float(np.median(rel)) if len(ds) else float("nan"), p=p, rel=dict(zip(ds, rel.tolist())))


def verdict(ok):
    return "ĐẠT" if ok else "TRƯỢT"


def synthetic(out):
    S = rows(f"{R}/synthetic.jsonl")
    if not S:
        return
    out.append("## S. Dữ liệu tổng hợp\n")
    out.append("| bài toán | W | n | CB | EGA | RAND | ORACLE | EGA vs CB (trung vị) | sin góc |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    med = {}
    for t, g in [("reg", "g1"), ("reg", "g2"), ("clf", "g1")]:
        for dt in ["oblique", "axis"]:
            for n in [1000, 5000]:
                c = [r for r in S if (r["task"], r["g"], r["dirtype"], r["n"]) == (t, g, dt, n)]
                rel = np.median([(r["EGA"] - r["CB"]) / r["CB"] for r in c])
                med[(t, g, dt, n)] = rel
                f = {k: np.median([r[k] for r in c]) for k in ["CB", "EGA", "RAND", "ORACLE", "sin_angle"]}
                out.append(f"| {t} {g} | {dt} | {n} | {f['CB']:.3f} | {f['EGA']:.3f} | {f['RAND']:.3f} | "
                           f"{f['ORACLE']:.3f} | {100 * rel:+.1f}% | {f['sin_angle']:.3f} |")
    ob = [r for r in S if r["task"] == "reg" and r["dirtype"] == "oblique"]
    ax = [r for r in S if r["task"] == "reg" and r["dirtype"] == "axis"]
    s1w = np.mean([r["EGA"] < r["CB"] for r in ob])
    s1m = np.median([(r["EGA"] - r["CB"]) / r["CB"] for r in ob])
    s2m = np.median([(r["EGA"] - r["CB"]) / r["CB"] for r in ax])
    s3w = np.mean([r["EGA"] < r["RAND"] for r in ob])
    s4 = np.mean([r["sin_angle"] for r in ob if r["n"] == 5000])
    s5 = all(med[("reg", g, "oblique", n)] < med[("reg", g, "axis", n)] for g in ["g1", "g2"] for n in [1000, 5000])
    out.append("")
    out.append(f"- S1: EGA < CB ở {100 * s1w:.0f}% ô xiên, giảm trung vị {-100 * s1m:.1f}% → {verdict(s1w >= .8 and s1m <= -.1)}")
    out.append(f"- S2: trục, trung vị thay đổi {100 * s2m:+.2f}% → {verdict(abs(s2m) <= .02)}")
    out.append(f"- S3: EGA < RAND ở {100 * s3w:.0f}% ô xiên → {verdict(s3w >= .8)}")
    out.append(f"- S4: sin góc trung bình (xiên, n=5000) {s4:.3f} → {verdict(s4 <= .3)}")
    out.append(f"- S5: lợi ích ở W xiên lớn hơn ở W trục cho mọi (g, n) → {verdict(s5)}\n")


def ablation(out):
    A = rows(f"{R}/ablation.jsonl")
    if not A:
        return
    E = errs(A + rows(f"{NEW}/EGA.jsonl") + rows("benchmark/results/baselines_v1.0.jsonl"))
    D = list(P.DATASETS)
    out.append("## A. Ablation trên 14 bộ\n")
    out.append("| biến thể | so với | thắng | TB | trung vị | p (một phía) |")
    out.append("|---|---|---|---|---|---|")
    res = {}
    for a, b in [("EGA_K1", "CatBoost"), ("EGA", "CatBoost"), ("EGA_K5", "CatBoost"), ("EGA_PCA", "CatBoost"),
                 ("EGA", "EGA_PCA"), ("EGA_PLGB", "CatBoost"), ("EGA_PLGB", "EGA"), ("LGB_EGA", "LightGBM"),
                 ("EGA_K1", "EGA"), ("EGA_K5", "EGA")]:
        c = compare(E, a, b, D)
        res[(a, b)] = c
        out.append(f"| {a} | {b} | {c['wins']}/{c['n']} | {100 * c['mean']:+.2f}% | {100 * c['median']:+.2f}% | {c['p']:.3f} |")
    out.append("")
    bad = {v: c["n"] - c["wins"] for (v, b), c in res.items() if b == "CatBoost" and v in ("EGA_K1", "EGA_K5")}
    out.append(f"- A1: số bộ kém CatBoost: {bad} → {verdict(all(x <= 7 for x in bad.values()))}")
    c = res[("EGA", "EGA_PCA")]
    out.append(f"- A2: EGA thắng PCA {c['wins']}/{c['n']}, p={c['p']:.3f} → {verdict(c['wins'] >= 9 and c['p'] < .05)}")
    c1, c2 = res[("EGA_PLGB", "CatBoost")], res[("EGA_PLGB", "EGA")]
    mad = float(np.median(np.abs(list(c2["rel"].values()))))
    out.append(f"- A3: mồi LightGBM thắng CatBoost {c1['wins']}/{c1['n']}, trung vị |chênh với EGA| {100 * mad:.2f}% → "
               f"{verdict(c1['wins'] >= 9 and mad <= .01)}")
    c = res[("LGB_EGA", "LightGBM")]
    out.append(f"- A4: EGA trên LightGBM thắng LightGBM {c['wins']}/{c['n']}, p={c['p']:.3f} → "
               f"{verdict(c['wins'] >= 9 and c['p'] < .05)}\n")


def extended(out):
    X = rows(f"{R}/extended.jsonl")
    if not X:
        return
    base = [r for r in rows("benchmark/results/baselines_v1.0.jsonl") if r["algorithm"] in ("CatBoost", "LightGBM", "XGBoost")]
    E = errs(X + base + rows(f"{NEW}/EGA.jsonl") + rows(f"{NEW}/RAND.jsonl"))
    D = list(P.ALL)
    out.append("## E. Benchmark mở rộng 35 bộ\n")
    failed = collections.Counter((r["algorithm"], r["dataset"]) for r in X if r.get("status") != "ok")
    if failed:
        out.append(f"Lỗi: {dict(failed)}\n")
    e1, e2 = compare(E, "EGA", "CatBoost", D), compare(E, "EGA", "RAND", D)
    out.append(f"- E1: EGA thắng CatBoost {e1['wins']}/{e1['n']}, TB {100 * e1['mean']:+.2f}%, trung vị "
               f"{100 * e1['median']:+.2f}%, p={e1['p']:.3f} → {verdict(e1['wins'] >= .6 * e1['n'] and e1['p'] < .05)}")
    out.append(f"- E2: EGA thắng RAND {e2['wins']}/{e2['n']}, p={e2['p']:.3f} → "
               f"{verdict(e2['wins'] >= .6 * e2['n'] and e2['p'] < .05)}")
    ex = compare(E, "EGA", "CatBoost", list(P.EXTRA))
    out.append(f"- Riêng 21 bộ mới: EGA thắng CatBoost {ex['wins']}/{ex['n']}, TB {100 * ex['mean']:+.2f}%, p={ex['p']:.3f}")
    algos = ["CatBoost", "LightGBM", "XGBoost", "EGA"]
    ranks = collections.defaultdict(list)
    for d in D:
        if all((a, d) in E for a in algos):
            v = np.array([E[(a, d)] for a in algos])
            for a, rk in zip(algos, v.argsort().argsort() + 1):
                ranks[a].append(rk)
    out.append("- E3 hạng trung bình: " + ", ".join(f"{a} {np.mean(ranks[a]):.2f}" for a in algos) + "\n")
    out.append("| bộ | EGA vs CatBoost |")
    out.append("|---|---|")
    for d, v in sorted(e1["rel"].items(), key=lambda t: t[1]):
        out.append(f"| {d}{' (mới)' if d in P.EXTRA else ''} | {100 * v:+.2f}% |")
    out.append("")
    dg = {r["dataset"]: r for r in rows(f"{R}/diag.jsonl")}
    if dg:
        ds = [d for d in e1["rel"] if d in dg]
        rho, p = spearmanr([dg[d]["obliqueness"] for d in ds], [e1["rel"][d] for d in ds])
        out.append(f"- D1 (khám phá): Spearman(độ xiên O, sai số tương đối) = {rho:.3f}, p={p:.3f} trên {len(ds)} bộ → "
                   f"{verdict(rho < 0 and p < .05)}\n")


def ega2(out):
    G = rows(f"{R}/ega2.jsonl")
    if not G:
        return
    base = [r for r in rows("benchmark/results/baselines_v1.0.jsonl") if r["algorithm"] == "CatBoost"]
    E = errs(G + rows(f"{R}/extended.jsonl") + base + rows(f"{NEW}/EGA.jsonl"))
    out.append("## F. EGA-2 (EGA2.md)\n")
    f1 = compare(E, "EGA2", "CatBoost", list(P.DATASETS))
    bad = sum(v > .01 for v in f1["rel"].values())
    bad_ega = sum(v > .01 for v in compare(E, "EGA", "CatBoost", list(P.DATASETS))["rel"].values())
    f3, f4 = compare(E, "EGA2", "CatBoost", list(P.ALL)), compare(E, "EGA2", "EGA", list(P.ALL))
    out.append(f"- F1: 14 bộ, EGA-2 thắng CatBoost {f1['wins']}/{f1['n']}, TB {100 * f1['mean']:+.2f}%, p={f1['p']:.3f} → "
               f"{verdict(f1['wins'] >= 10 and f1['p'] < .05)}")
    out.append(f"- F2: số bộ kém CatBoost > 1%: EGA-2 {bad}, EGA {bad_ega} → {verdict(bad <= 1)}")
    out.append(f"- F3: 35 bộ, thắng CatBoost {f3['wins']}/{f3['n']}, TB {100 * f3['mean']:+.2f}%, trung vị "
               f"{100 * f3['median']:+.2f}%, p={f3['p']:.4f} → {verdict(f3['wins'] >= .6 * f3['n'] and f3['p'] < .01)}")
    out.append(f"- F4: 35 bộ, EGA-2 thắng EGA {f4['wins']}/{f4['n']}, TB {100 * f4['mean']:+.2f}% → "
               f"{verdict(f4['wins'] >= .5 * f4['n'])}")
    aug = collections.Counter(bool(r["best_cfg"]["aug"]) and r["extra"]["k_used"] > 0 for r in G if r["status"] == "ok")
    out.append(f"- Cấu hình được chọn có thêm cột: {aug[True]}/{sum(aug.values())} lần chạy\n")
    out.append("| bộ | EGA-2 vs CatBoost | EGA vs CatBoost |")
    out.append("|---|---|---|")
    e = compare(E, "EGA", "CatBoost", list(P.ALL))["rel"]
    for d, v in sorted(f3["rel"].items(), key=lambda t: t[1]):
        out.append(f"| {d} | {100 * v:+.2f}% | {100 * e.get(d, float('nan')):+.2f}% |")
    out.append("")


def main():
    out = ["# Nghiên cứu EGA: kết quả theo PREREG.md (tự sinh bởi analyze.py)\n"]
    synthetic(out)
    ablation(out)
    extended(out)
    ega2(out)
    open(f"{R}/RESULTS_raw.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
