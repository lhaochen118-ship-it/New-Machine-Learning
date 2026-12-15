"""GRAFT: Gated Residual Adjustment by an inFinite random Tree process.

A greedy boosted forest b (CatBoost) is corrected by the exact posterior mean of an infinite random oblivious forest
in rank space (the ROF kernel of round 8), fitted to honest (cross-fitted) residuals of b and shrunk by a closed-form
leave-one-out gate. See docs/graft_theory.md and docs/graft_algorithm_spec.md.
"""
from .core import InfiniteForestGP, loo_gate, sure_gate, working_response  # noqa: F401
