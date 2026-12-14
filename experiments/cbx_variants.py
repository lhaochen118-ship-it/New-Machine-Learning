"""CBX: CatBoost component ablation (round 5). Plan: docs/cbx_plan.md (pushed before the run).

Each variant is the benchmark's CatBoost (same 8-configuration grid, same inner early-stopping split,
same validation selection, single thread) with one setting changed. Actual defaults of CatBoost 1.2.10
on these data (checked with get_all_params()): boosting_type=Plain, random_strength=1,
bootstrap_type=MVS (subsample 0.8), border_count=254, feature_border_type=GreedyLogSum,
score_function=Cosine, leaf_estimation_method=Newton, leaf_estimation_iterations=1 (RMSE) / 10 (Logloss).

Run one variant:  python -m benchmark.run --algos experiments.cbx_variants:A2 --out results/round5_cbx/A2.jsonl
"""
from benchmark.baselines import _boost
from benchmark.registry import Algorithm

BASE_GRID = [dict(learning_rate=a, depth=b, l2_leaf_reg=c) for a, b, c in
             [(0.1, 6, 3), (0.05, 6, 3), (0.1, 4, 3), (0.1, 8, 3), (0.1, 6, 1), (0.1, 6, 10),
              (0.05, 8, 10), (0.03, 6, 3)]]

CHANGES = {
    "A0": {},                                          # reference: must reproduce the stored CatBoost runs
    "A1": {"boosting_type": "Ordered"},                # turns ON ordered boosting (default here is Plain)
    "A2": {"random_strength": 0},                      # no random noise on split scores
    "A3": {"bootstrap_type": "No"},                    # no MVS row subsampling
    "A4": {"border_count": 64},                        # 64 instead of 254 candidate thresholds
    "A5": {"feature_border_type": "Median"},           # quantile thresholds instead of GreedyLogSum
    "A6": {"score_function": "L2"},                    # L2 split gain instead of Cosine
    "A7": {"leaf_estimation_iterations": 1},           # one Newton step per leaf (changes classification only)
    "A8": {"random_strength": 0, "bootstrap_type": "No", "border_count": 64, "feature_border_type": "Median",
           "score_function": "L2", "leaf_estimation_iterations": 1},  # all off: plain oblivious Newton booster
}


def _algo(key):
    return Algorithm(f"CBX_{key}", "Gradient boosting", [dict(g, **CHANGES[key]) for g in BASE_GRID],
                     _boost("catboost"), f"CatBoost ablation {key}: {CHANGES[key] or 'none'}",
                     {"change": CHANGES[key]})


A0, A1, A2, A3, A4, A5, A6, A7, A8 = (_algo(k) for k in CHANGES)

# Addendum 1 (docs/cbx_plan.md): start from A8 and switch ONE component back to CatBoost's default.
_RESTORE = {"B2": "random_strength", "B3": "bootstrap_type", "B4": "border_count", "B5": "feature_border_type",
            "B6": "score_function", "B7": "leaf_estimation_iterations"}
for _k, _p in _RESTORE.items():
    CHANGES[_k] = {q: v for q, v in CHANGES["A8"].items() if q != _p}
B2, B3, B4, B5, B6, B7 = (_algo(k) for k in _RESTORE)
