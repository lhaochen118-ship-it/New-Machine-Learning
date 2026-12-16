"""Round 10 gates (docs/round10_plan.md). Reads every result file it knows; prints each check with PASS/FAIL.

    python experiments/round10_eval.py
"""
import collections, glob, json, os, sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from experiments.round9_stats import boot_ci, holm  # noqa: E402

FILES = [os.path.join(ROOT, p) for p in ["benchmark/results/baselines_v1.0.jsonl",
                                         "benchmark/ega_study/results/extended.jsonl",
                                         "benchmark/results/round9/explore14_graft.jsonl",
                                         "benchmark/results/round9/confirm21_graft.jsonl"]]
FILES += sorted(glob.glob(os.path.join(ROOT, "benchmark/results/round10/*.jsonl")))
WAVE0 = ["MagicTelescope", "pol", "eye_movements", "cpu_act", "elevators", "wine_quality"]
CLF14 = ["electricity", "MagicTelescope", "house_16H", "pol", "credit", "eye_movements", "california"]
EXTRA = ["Bioresponse", "Diabetes130US", "Higgs", "MiniBooNE", "bank-marketing", "covertype",
         "default-of-credit-card-clients", "heloc", "jannis", "Brazilian_houses", "MiamiHousing2016", "abalone",
         "delays_zurich_transport", "house_16H_reg", "house_sales", "medical_charges", "nyc-taxi-green-dec-2016",
         "pol_reg", "sulfur", "superconduct", "yprop_4_1"]
EXTRA_CLF = EXTRA[:9]
EXTRA20 = [d for d in EXTRA if d != "Bioresponse"]

E = collections.defaultdict(dict)   # (algo, version) -> (ds, seed) -> error
T = collections.defaultdict(dict)   # (algo, version) -> (ds, seed) -> tuning + setup time
X = collections.defaultdict(dict)   # extra info
for f in FILES:
    if not os.path.exists(f):
        continue
    for line in open(f):
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        k = (r["algorithm"], r.get("benchmark_version", "1.0"))
        E[k][(r["dataset"], r["seed"])] = 1 - r["test_" + r["main_metric"]]
        T[k][(r["dataset"], r["seed"])] = r.get("tuning_time_s", np.nan) + r.get("setup_time_s", 0.0)
        X[k][(r["dataset"], r["seed"])] = r.get("extra", {})


def have(a, ds, seeds, v="1.0"):
    return all((d, s) in E[(a, v)] for d in ds for s in seeds)


def compare(a, b, ds, seeds, v="1.0"):
    """Per dataset: mean rel (a vs b) and mean absolute difference over seeds; only datasets complete for both."""
    keep = [d for d in ds if have(a, [d], seeds, v) and have(b, [d], seeds, v)]
    rel = np.array([np.mean([(E[(a, v)][(d, s)] - E[(b, v)][(d, s)]) / E[(b, v)][(d, s)] for s in seeds]) for d in keep])
    dif = np.array([np.mean([E[(a, v)][(d, s)] - E[(b, v)][(d, s)] for s in seeds]) for d in keep])
    nz = dif[dif != 0]
    p = wilcoxon(nz, alternative="less").pvalue if len(nz) >= 2 else 1.0
    return dict(keep=keep, rel=rel, dif=dif, p=p, w=int((dif < 0).sum()), t=int((dif == 0).sum()), l=int((dif > 0).sum()))


def show(tag, c, seeds):
    if not c["keep"]:
        print(f"{tag}: no complete data")
        return
    ci = boot_ci(c["rel"]) if len(c["rel"]) > 2 else (np.nan, np.nan)
    print(f"{tag}: n={len(c['keep'])} seeds={seeds} W/T/L {c['w']}/{c['t']}/{c['l']}  mean {c['rel'].mean()*100:+.2f}%"
          f"  median {np.median(c['rel'])*100:+.2f}%  CI [{ci[0]*100:+.2f},{ci[1]*100:+.2f}]  p<{c['p']:.4f}  "
          f"max {c['rel'].max()*100:+.2f}%")


def per_ds(c):
    return "  ".join(f"{d[:14]} {r*100:+.2f}" for d, r in zip(c["keep"], c["rel"]))


def time_ratio(a, ds, seeds, base="CatBoost"):
    r = [T[(a, "1.0")][(d, s)] / T[(base, "1.0")][(d, s)] for d in ds for s in seeds
         if (d, s) in T[(a, "1.0")] and (d, s) in T[(base, "1.0")]]
    return float(np.median(r)) if r else np.nan


S3, S5 = [0, 1, 2], [0, 1, 2, 3, 4]
print("=" * 30, "Direction 0", "=" * 30)
c = compare("GRAFT", "CatBoost_RS100", EXTRA20, S5)  # amendment 2026-12-16: Bioresponse dropped (cost)
show("0a GRAFT vs CatBoost_RS100 (20 x 5)", c, S5)
if c["keep"]:
    print("   per dataset:", per_ds(c))
    print("   0a", "PASS" if len(c["keep"]) == 20 and c["p"] < 0.05 and c["rel"].mean() < 0 else "FAIL (or incomplete)")
    show("   (info) CatBoost_RS100 vs CatBoost", compare("CatBoost_RS100", "CatBoost", EXTRA20, S5), S5)
    print("   (info) RS100 tuning time / CatBoost:", round(time_ratio("CatBoost_RS100", EXTRA20, S5), 1),
          " GRAFT:", round(time_ratio("GRAFT", EXTRA20, S5), 1))
B4 = ["nyc-taxi-green-dec-2016", "MiniBooNE", "elevators", "house_sales"]
for d in B4:
    row = []
    for a in ["CatBoost", "CatBoost_B1024", "CatBoost_B4096", "GRAFT"]:
        if have(a, [d], S5):
            row.append(f"{a} {np.mean([E[(a, '1.0')][(d, s)] for s in S5]):.5f}")
    print(f"0b {d}: " + "  ".join(row))
d = "nyc-taxi-green-dec-2016"
if all(have(a, [d], S5) for a in ["CatBoost", "CatBoost_B1024", "CatBoost_B4096", "GRAFT"]):
    e = {a: np.mean([E[(a, "1.0")][(d, s)] for s in S5]) for a in ["CatBoost", "CatBoost_B1024", "CatBoost_B4096", "GRAFT"]}
    frac = (e["CatBoost"] - min(e["CatBoost_B1024"], e["CatBoost_B4096"])) / (e["CatBoost"] - e["GRAFT"])
    print(f"   0b nyc-taxi: share of GRAFT's gain recovered by more borders = {frac*100:.0f}% ->",
          "resolution explains most of it" if frac >= 0.5 else "resolution does not explain most of it")
for a in ["GPBoost"]:
    for b in ["GRAFT", "CatBoost", "LightGBM"]:
        c = compare(a, b, WAVE0, [0])
        show(f"0c {a} vs {b} (6 x seed 0, descriptive)", c, [0])
        if c["keep"]:
            print("   per dataset:", per_ds(c))
cs = [compare("GRAFT", k, EXTRA20, S3) for k in ["GRAFT_RBF", "GRAFT_LAPARD"]]
for k, c in zip(["GRAFT_RBF", "GRAFT_LAPARD"], cs):
    show(f"0d GRAFT vs {k} (20 x 3)", c, S3)
    if c["keep"]:
        print("   per dataset:", per_ds(c))
if all(len(c["keep"]) == 20 for c in cs):
    h = holm([c["p"] for c in cs])
    print("   0d Holm:", [round(x, 4) for x in h], "PASS (forest kernel contributes)" if all(x < 0.05 for x in h) else "FAIL")
c = compare("GRAFT", "STACK_GP", EXTRA20, S3)
show("0e GRAFT vs STACK_GP (20 x 3)", c, S3)
if c["keep"]:
    print("   per dataset:", per_ds(c))
    print("   0e", "PASS (cross-fitted residuals + gate contribute)" if len(c["keep"]) == 20 and c["p"] < 0.05 and c["rel"].mean() < 0 else "FAIL (or incomplete)")
for d in ["eye_movements", "electricity"]:
    c = compare("GRAFT", "CatBoost", [d], S5, v="1.1")
    if c["keep"]:
        print(f"0f v1.1 {d}: GRAFT vs CatBoost rel {c['rel'][0]*100:+.2f}%   (v1.0: {compare('GRAFT', 'CatBoost', [d], S5)['rel'][0]*100:+.2f}%)")


def wave0(name, ds, mean_max, wins_min, worst_max, ref="GRAFT"):
    c = compare(name, ref, ds, S3)
    show(f"Wave 0 {name} vs {ref}", c, S3)
    if not c["keep"]:
        return None
    print("   per dataset:", per_ds(c))
    ok = len(c["keep"]) == len(ds) and c["rel"].mean() <= mean_max and c["w"] >= wins_min and c["rel"].max() <= worst_max
    print(f"   Wave 0 {name}:", "PASS" if ok else "FAIL")
    return ok


print("=" * 30, "Directions 1-5, Wave 0", "=" * 30)
c = compare("GRAFT_FAST", "GRAFT", WAVE0, S3)
show("Wave 0 GRAFT_FAST vs GRAFT", c, S3)
if c["keep"]:
    print("   per dataset:", per_ds(c))
    tr = time_ratio("GRAFT_FAST", WAVE0, S3)
    print(f"   time ratio vs CatBoost {tr:.1f} (GRAFT {time_ratio('GRAFT', WAVE0, S3):.1f});",
          "nystrom used in", sum(v.get("nystrom", False) for v in X[("GRAFT_FAST", "1.0")].values()), "jobs")
    ok = len(c["keep"]) == 6 and np.median(np.abs(c["rel"])) <= 0.002 and c["rel"].mean() <= 0.003 and tr <= 4
    print("   Wave 0 GRAFT_FAST:", "PASS" if ok else "FAIL")
wave0("GRAFT_LOOGEO", WAVE0, -0.005, 4, 0.01)
wave0("GRAFT_BF", WAVE0, -0.005, 4, 0.01)
wave0("GRAFT_LGBM", WAVE0, -0.01, 4, 0.02, ref="LightGBM")
wave0("GRAFT_XGB", WAVE0, -0.01, 4, 0.02, ref="XGBoost")
wave0("GRAFT_XGB_FIX", WAVE0, -0.01, 4, 0.02, ref="XGBoost")  # amendment 2026-12-16 05:15 (bug fix)
wave0("GRAFT_LAPLACE", CLF14, -0.003, 4, 0.01)
for a in ["GRAFT_LOOGEO", "GRAFT_BF"]:
    acc = [v.get("accepted", v.get("backfit_used")) for v in X[(a, "1.0")].values()]
    if acc:
        print(f"   {a}: new geometry / second round kept in {sum(bool(x) for x in acc)}/{len(acc)} fitted models")

print("=" * 30, "Confirmation (20 extra datasets x seeds 0-2)", "=" * 30)
fam = {}
for a, ds in [("GRAFT_LOOGEO", EXTRA20), ("GRAFT_BF", EXTRA20), ("GRAFT_LAPLACE", EXTRA_CLF[1:])]:
    c = compare(a, "GRAFT", ds, S3)
    if c["keep"]:
        show(f"Confirm {a} vs GRAFT", c, S3)
        print("   per dataset:", per_ds(c))
        show(f"   {a} vs CatBoost", compare(a, "CatBoost", ds, S3), S3)
        fam[a] = (c, len(c["keep"]) == len(ds))
if fam:
    names = list(fam)
    h = holm([fam[n][0]["p"] for n in names])
    for n, hp in zip(names, h):
        c, full = fam[n]
        print(f"   {n}: Holm p {hp:.4f} ->", "PASS" if full and hp < 0.05 and c["rel"].mean() < 0 else "FAIL (or incomplete)")
c = compare("GRAFT_FAST", "GRAFT", EXTRA20, S3)
if c["keep"]:
    show("Confirm GRAFT_FAST vs GRAFT", c, S3)
    print("   per dataset:", per_ds(c))
    tr = time_ratio("GRAFT_FAST", EXTRA20, S3)
    print(f"   time ratio vs CatBoost {tr:.1f} (GRAFT {time_ratio('GRAFT', EXTRA20, S3):.1f})")
    print("   Confirm GRAFT_FAST:", "PASS" if len(c["keep"]) == 20 and np.median(np.abs(c["rel"])) <= 0.002
          and c["rel"].mean() <= 0.003 and tr <= 4 else "FAIL (or incomplete)")
    show("   GRAFT_FAST vs CatBoost", compare("GRAFT_FAST", "CatBoost", EXTRA20, S3), S3)
cs = {}
for a, b in [("GRAFT_LGBM", "LightGBM"), ("GRAFT_XGB", "XGBoost"), ("GRAFT_XGB_FIX", "XGBoost")]:
    c = compare(a, b, EXTRA20, S3)
    if c["keep"]:
        show(f"Confirm {a} vs {b}", c, S3)
        print("   per dataset:", per_ds(c))
        show(f"   (info) {a} vs GRAFT", compare(a, "GRAFT", EXTRA20, S3), S3)
        cs[a] = c
if cs:
    h = holm([c["p"] for c in cs.values()])
    for (a, c), hp in zip(cs.items(), h):
        print(f"   {a}: Holm p {hp:.4f} ->", "PASS" if len(c["keep"]) == 20 and hp < 0.05 and c["rel"].mean() <= -0.01 else "FAIL (or incomplete)")

# ---------------------------------------------------------------- amendment 2026-12-16 05:40 (Long's rule)
print("=" * 30, "Relaxed rule (amendment 05:40)", "=" * 30)


def relaxed_wave0(name, ds, ref="GRAFT", time_cap=None):
    c = compare(name, ref, ds, S3)
    if not c["keep"]:
        print(f"Relaxed Wave 0 {name}: no complete data")
        return None
    show(f"Relaxed Wave 0 {name} vs {ref}", c, S3)
    print("   per dataset:", per_ds(c))
    ok = len(c["keep"]) == len(ds) and c["rel"].mean() <= 0 and c["rel"].max() <= 0.05
    if time_cap is not None:
        tr, tg = time_ratio(name, ds, S3), time_ratio("GRAFT", ds, S3)
        print(f"   time ratio vs CatBoost {tr:.1f} (GRAFT {tg:.1f})")
        ok = len(c["keep"]) == len(ds) and c["rel"].mean() <= 0.005 and c["rel"].max() <= 0.05 and tr <= time_cap * tg
    print(f"   Relaxed Wave 0 {name}:", "PASS -> confirmation" if ok else "not passed")
    return ok


def tier(c, hp, full):
    m = c["rel"].mean()
    if not full:
        return "incomplete"
    if hp < 0.05 and m < 0:
        return "Strong Success"
    if m < 0 and (hp < 0.10 or c["w"] > c["l"]):
        return "Promising"
    if abs(m) <= 0.005:
        return "Inconclusive"
    if m > 0.01 and c["l"] > c["w"]:
        return "Failed"
    return "mildly negative -> try more variants"


for a in ["GRAFT_LOOGEO", "GRAFT_BF"]:
    relaxed_wave0(a, WAVE0)
relaxed_wave0("GRAFT_LGBM", WAVE0, ref="LightGBM")
relaxed_wave0("GRAFT_XGB_FIX", WAVE0, ref="XGBoost")
relaxed_wave0("GRAFT_FAST", WAVE0, time_cap=0.5)
relaxed_wave0("GRAFT_FAST2", WAVE0, time_cap=0.5)
relaxed_wave0("GRAFT_LAPLACE", CLF14)
relaxed_wave0("GRAFT_LAPLACE2", CLF14)
fam = {}
for a, b in [("GRAFT_LOOGEO", "GRAFT"), ("GRAFT_BF", "GRAFT"), ("GRAFT_LGBM", "LightGBM"), ("GRAFT_XGB_FIX", "XGBoost"),
             ("GRAFT_FAST2", "GRAFT"), ("GRAFT_LAPLACE2", "GRAFT")]:
    ds = EXTRA_CLF[1:] if "LAPLACE" in a else EXTRA20
    c = compare(a, b, ds, S3)
    if c["keep"]:
        fam[a] = (b, c, len(c["keep"]) == len(ds))
if fam:
    h = holm([v[1]["p"] for v in fam.values()])
    for (a, (b, c, full)), hp in zip(fam.items(), h):
        show(f"Relaxed confirm {a} vs {b}", c, S3)
        print("   per dataset:", per_ds(c))
        print(f"   Holm p {hp:.4f} -> {tier(c, hp, full)}")

# ---------------------------------------------------------------- direction S (amendment 06:40)
print("=" * 30, "Direction S (stacking), dev 14 x seeds 0-2", "=" * 30)
DEV14 = ["electricity", "MagicTelescope", "house_16H", "pol", "credit", "eye_movements", "california", "cpu_act",
         "elevators", "Ailerons", "houses", "wine_quality", "Bike_Sharing_Demand", "diamonds"]
for a, b in [("STACK_GP", "CatBoost"), ("STACK_GP", "GRAFT"), ("GRAFT", "CatBoost")]:
    c = compare(a, b, DEV14, S3)
    if c["keep"]:
        show(f"(descriptive) {a} vs {b}", c, S3)
        print("   per dataset:", per_ds(c))
relaxed_wave0("GRAFT_G3", DEV14)
relaxed_wave0("STACK_GP3", DEV14, ref="STACK_GP")
for a in ["GRAFT_G3", "STACK_GP3"]:
    c = compare(a, "CatBoost", DEV14, S3)
    if c["keep"]:
        show(f"   (info) {a} vs CatBoost", c, S3)
for d in ["eye_movements", "electricity"]:
    for a in ["STACK_GP", "GRAFT"]:
        c = compare(a, "CatBoost", [d], S5, v="1.1")
        if c["keep"]:
            print(f"S v1.1 {d}: {a} vs CatBoost rel {c['rel'][0]*100:+.2f}%")
