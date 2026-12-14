"""SEB: Self-Excluded Boosting (round 4). Honest (leave-one-out) training predictions for the
gradients, optional t-statistic leaf shrinkage, on top of LightGBM or CatBoost tree structures.
See docs/next_directions.md and docs/seb_wave0_plan.md."""
from .core import SEBLightGBM, SEBCatBoost

__all__ = ["SEBLightGBM", "SEBCatBoost"]
