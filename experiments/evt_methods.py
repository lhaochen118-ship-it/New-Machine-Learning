"""Methods for the round-3 (evidence trees) experiments.  The new methods run at ONE
configuration that was frozen in docs/evt_experiment_plan.md before Wave 0; they are not
tuned per dataset (only internal early stopping on a 15% validation split).  Baselines are
the round-2 baselines, unchanged, each tuned by 3-fold grid search on the primary metric."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from evtrees import (EvidenceBoostClassifier, EvidenceBoostRegressor, EvidenceForestClassifier,  # noqa: E402
                     EvidenceForestRegressor)
from qsa_methods import BASELINES, STRONG  # noqa: E402,F401
from qsa_methods import make_method as make_qsa  # noqa: E402

BOOST = dict(learning_rate=0.1, max_rounds=1000, patience=30, max_depth=6, min_leaf=20, lam=1.0, max_bins=64,
             validation_fraction=0.15, split_rule="always", temperature="val", soft_scope="cut")
FOREST = dict(n_estimators=200, max_depth=16, min_leaf=2, max_bins=64, split_rule="always")

NEW = {
    "E1-EvBoostSoft": ("boost", dict(mode="soft", refit_soft=True)),
    "E2-EvBoostPrune": ("boost", dict(mode="prune", refit_soft=False)),
    "E3-EvForestSoft": ("forest", dict(mode="soft")),
    # ablations: same trees, MAP (hard) routing, no averaging
    "E12-EvBoostHard": ("boost", dict(mode="hard", refit_soft=False)),
    "E3-EvForestHard": ("forest", dict(mode="hard")),
    # Wave-1 component ablation for E1: soft routing without the soft leaf refit
    "E1-noRefit": ("boost", dict(mode="soft", refit_soft=False)),
}
CANDIDATES = ["E1-EvBoostSoft", "E2-EvBoostPrune", "E3-EvForestSoft"]
ABLATION_OF = {"E1-EvBoostSoft": "E12-EvBoostHard", "E2-EvBoostPrune": "E12-EvBoostHard",
               "E3-EvForestSoft": "E3-EvForestHard"}


def make_method(name, task, seed, d):
    if name not in NEW:
        return make_qsa(name, task, seed, d)
    kind, kw = NEW[name]
    clf = task == "clf"
    if kind == "boost":
        cls = EvidenceBoostClassifier if clf else EvidenceBoostRegressor
        return cls(**BOOST, **kw, random_state=seed)
    cls = EvidenceForestClassifier if clf else EvidenceForestRegressor
    return cls(**FOREST, **kw, random_state=seed)
