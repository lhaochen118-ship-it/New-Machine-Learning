"""R2SL plug-ins for benchmark.run (tuned regime: the 8 CatBoost baseline configurations, picked on the outer
validation split like every stored baseline). Regression only (R2SL v1.0).

    python -m benchmark.run --algos benchmark.plugins.r2sl_plugin:R2SL_E --datasets cpu_act --seeds 0

The v1.0 mechanism comparisons of Wave 1 use the fixed configuration CATBOOST_GRID[0] instead and run through
experiments/r2sl/wave1.py, which shares one backbone fit across variants.
"""
from benchmark.plugins._common import CATBOOST_GRID
from benchmark.registry import Algorithm
from r2sl import R2SLRegressor
from r2sl.backbone import CatBoostBackbone


def _make(mode, variant):
    def make(cfg, task, seed):
        if task != "reg":
            raise ValueError("R2SL v1.0 supports numeric regression only")
        return R2SLRegressor(seed=seed, backbone_factory=lambda: CatBoostBackbone(cfg, seed), mode=mode,
                             variant=variant)
    return make


_FIXED = {"split": "B0 .55 / A .125 / B .125 / C rest", "ridge_lambda": 0.1, "top_k": 3,
          "gammas": [0.25, 0.5, 0.75, 1.0], "cap": 16, "delta": 0.05}

R2SL_S = Algorithm(name="R2SL_S", family="Gradient boosting + residual subspace (mới)", grid=CATBOOST_GRID,
                   make=_make("strict", "full"), fixed_params=_FIXED,
                   description="CatBoost trên B0 + hiệu chỉnh phần dư được chọn bằng điểm lặp A/B, chứng nhận trên C.")
R2SL_E = Algorithm(name="R2SL_E", family="Gradient boosting + residual subspace (mới)", grid=CATBOOST_GRID,
                   make=_make("explore", "full"), fixed_params=_FIXED,
                   description="Như R2SL_S nhưng chọn ứng viên có mức giảm MSE thô tốt nhất trên C (không chứng nhận).")
