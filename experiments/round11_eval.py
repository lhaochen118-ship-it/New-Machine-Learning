"""Round 11 (docs/round11_plan.md): fresh datasets from tabular_data/. Error = 1 - ROC-AUC (clf) or 1 - R^2 (reg)."""
import collections, glob, json, os, sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from experiments.round9_stats import boot_ci, holm  # noqa: E402

DS = open(os.path.join(ROOT, "benchmark/results/round11/datasets.txt")).read().split()
GROUP = {"kick": "temporal", "hotel_booking_demand": "temporal", "california_house_prices_2020": "temporal",
         "sberbank_housing_market_forecasting": "temporal", "acquire_valued_shoppers_challenge": "temporal",
         "musk": "grouped", "video_game_fps_prediction": "grouped", "video_transcoding_time_prediction": "grouped",
         "5g_energy_consumption": "grouped", "sat11_hand_algo_runtime": "grouped", "hiva_agnostic": "highdim",
         "santander_transaction_value": "highdim", "kdd_cup_09_appetency": "imbalanced",
         "aps_failure": "imbalanced", "polish_companies_bankruptcy": "imbalanced",
         "taiwanese_bankruptcy_prediction": "imbalanced", "give_me_some_credit": "imbalanced",
         "santander_customer_satisfaction": "imbalanced", "airfoil_self_noise": "small",
         "concrete_compressive_strength": "small", "qsar_aquatic_toxicity": "small", "heart_disease_cleveland": "small",
         "credit_g": "small", "forest_fires": "small"}
S3 = [0, 1, 2]
E = collections.defaultdict(dict)
T = collections.defaultdict(dict)
for f in sorted(glob.glob(os.path.join(ROOT, "benchmark/results/round11/*.jsonl"))):
    for line in open(f):
        r = json.loads(line)
        if r.get("status") == "ok":
            E[r["algorithm"]][(r["dataset"], r["seed"])] = 1 - r["test_" + r["main_metric"]]
            T[r["algorithm"]][(r["dataset"], r["seed"])] = r.get("tuning_time_s", np.nan) + r.get("setup_time_s", 0.0)


def group(d):
    n = d.split(":", 1)[1]
    return "grinsztajn_cat" if d.startswith("gc:") else GROUP.get(n, "large")


def compare(a, b, ds=DS):
    keep = [d for d in ds if all((d, s) in E[a] and (d, s) in E[b] for s in S3)]
    rel = np.array([np.mean([(E[a][(d, s)] - E[b][(d, s)]) / abs(E[b][(d, s)]) for s in S3]) for d in keep])
    dif = np.array([np.mean([E[a][(d, s)] - E[b][(d, s)] for s in S3]) for d in keep])
    nz = dif[dif != 0]
    p = wilcoxon(nz, alternative="less").pvalue if len(nz) >= 2 else 1.0
    return dict(keep=keep, rel=rel, p=p, w=int((dif < 0).sum()), t=int((dif == 0).sum()), l=int((dif > 0).sum()))


def show(tag, c):
    if not c["keep"]:
        print(tag, ": no complete data")
        return
    ci = boot_ci(c["rel"]) if len(c["rel"]) > 2 else (np.nan, np.nan)
    print(f"{tag}: n={len(c['keep'])} W/T/L {c['w']}/{c['t']}/{c['l']} mean {c['rel'].mean()*100:+.2f}% median "
          f"{np.median(c['rel'])*100:+.2f}% CI [{ci[0]*100:+.2f},{ci[1]*100:+.2f}] p<{c['p']:.4f} max {c['rel'].max()*100:+.2f}%")


def tier(c, hp):
    m, full = c["rel"].mean(), len(c["keep"]) == len(DS)
    if hp < 0.05 and m < 0:
        t = "Strong Success"
    elif m < 0 and (hp < 0.10 or c["w"] > c["l"]):
        t = "Promising"
    elif abs(m) <= 0.005:
        t = "Inconclusive"
    elif m > 0.01 and c["l"] > c["w"]:
        t = "Failed"
    else:
        t = "mildly negative -> more variants / datasets"
    return t + ("" if full else f" (only {len(c['keep'])}/{len(DS)} datasets complete)")


prim = [("STACK_GP_C64", "CatBoost"), ("GRAFT_C64", "CatBoost"), ("STACK_GP_C64", "GRAFT_C64")]
cs = [compare(a, b) for a, b in prim]
h = holm([c["p"] for c in cs]) if all(c["keep"] for c in cs) else [np.nan] * 3
print("=" * 25, "Primary (Holm over 3)", "=" * 25)
for (a, b), c, hp in zip(prim, cs, h):
    show(f"{a} vs {b}", c)
    if c["keep"]:
        print("   per dataset:", "  ".join(f"{d.split(':')[1][:14]} {r*100:+.2f}" for d, r in zip(c["keep"], c["rel"])))
        print(f"   Holm p {hp:.4f} -> {tier(c, hp)}")
print("=" * 25, "By group (descriptive)", "=" * 25)
for g in sorted({group(d) for d in DS}):
    ds = [d for d in DS if group(d) == g]
    for a, b in prim[:2]:
        show(f"[{g}] {a} vs {b}", compare(a, b, ds))
print("=" * 25, "Against every baseline (descriptive)", "=" * 25)
for a in ["STACK_GP_C64", "GRAFT_C64"]:
    for b in ["LightGBM", "XGBoost", "RandomForest", "ExtraTrees"]:
        show(f"{a} vs {b}", compare(a, b))
best = {}
for d in DS:
    cand = [b for b in ["CatBoost", "LightGBM", "XGBoost", "RandomForest", "ExtraTrees"] if all((d, s) in E[b] for s in S3)]
    if cand:
        best[d] = min(cand, key=lambda b: np.mean([E[b][(d, s)] for s in S3]))
for a in ["STACK_GP_C64", "GRAFT_C64"]:
    rel = [np.mean([(E[a][(d, s)] - E[b][(d, s)]) / abs(E[b][(d, s)]) for s in S3]) for d, b in best.items()
           if all((d, s) in E[a] for s in S3)]
    if rel:
        print(f"{a} vs best baseline per dataset: n={len(rel)} mean {np.mean(rel)*100:+.2f}% wins {sum(r < 0 for r in rel)}")
for a in ["GRAFT_C64", "STACK_GP_C64"]:
    r = [T[a][k] / T["CatBoost"][k] for k in T[a] if k in T["CatBoost"]]
    if r:
        print(f"time {a} / CatBoost: median {np.median(r):.1f}")
# Equal-budget check (docs/round10_11_reassessment.md, criteria fixed 2026-12-17 08:40 UTC before any result was read):
# each method vs CatBoost tuned with 100 configurations (CatBoost_RS100), Holm over the 2 comparisons, same tiers.
print("=" * 25, "Equal budget: vs CatBoost_RS100 (Holm over 2)", "=" * 25)
eq = [("GRAFT_C64", "CatBoost_RS100"), ("STACK_GP_C64", "CatBoost_RS100")]
ce = [compare(a, b) for a, b in eq]
he = holm([c["p"] for c in ce]) if all(len(c["keep"]) == len(DS) for c in ce) else [np.nan] * 2
for (a, b), c, hp in zip(eq, ce, he):
    show(f"{a} vs {b}", c)
    if c["keep"]:
        print("   per dataset:", "  ".join(f"{d.split(':')[1][:14]} {r*100:+.2f}" for d, r in zip(c["keep"], c["rel"])))
        print(f"   Holm p {hp:.4f} -> {tier(c, hp)}")
show("   (info) CatBoost_RS100 vs CatBoost", compare("CatBoost_RS100", "CatBoost"))
r = [T["CatBoost_RS100"][k] / T["CatBoost"][k] for k in T["CatBoost_RS100"] if k in T["CatBoost"]]
if r:
    print(f"   (info) tuning time CatBoost_RS100 / CatBoost: median {np.median(r):.1f}")
