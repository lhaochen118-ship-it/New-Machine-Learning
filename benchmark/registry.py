"""Algorithm registry. An algorithm is a name, a family, a list of exactly GRID_SIZE configurations and a
`make(cfg, task, seed)` function that returns an unfitted estimator with fit(X, y) and predict(X)
(classifiers should also have predict_proba or decision_function).

Adding a new algorithm (see benchmark/plugins/pst_plugin.py for a full example):

    from benchmark.registry import Algorithm
    ALGORITHM = Algorithm(name="MyAlgo", family="...", grid=[{...}] * 8, make=my_make, description="...")

then run   python -m benchmark.evaluate --algo mypackage.mymodule:ALGORITHM
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Callable

from .protocol import GRID_SIZE


@dataclass
class Algorithm:
    name: str
    family: str
    grid: list
    make: Callable  # (cfg: dict, task: "clf"|"reg", seed: int) -> estimator
    description: str = ""
    fixed_params: dict = field(default_factory=dict)  # shown in the Excel file
    tasks: tuple = ("clf", "reg")

    def check(self):
        if len(self.grid) != GRID_SIZE:
            raise ValueError(f"{self.name}: grid must have exactly {GRID_SIZE} configurations "
                             f"(the benchmark's equal tuning budget), got {len(self.grid)}")
        return self


_REGISTRY: dict[str, Algorithm] = {}


def register(algo: Algorithm):
    _REGISTRY[algo.name] = algo.check()
    return algo


def get(name_or_path: str) -> Algorithm:
    """A registered name (e.g. 'CatBoost') or 'module.path:ATTRIBUTE' for a plug-in."""
    if ":" in name_or_path:
        mod, attr = name_or_path.split(":", 1)
        algo = getattr(importlib.import_module(mod), attr)
        return algo.check()
    from . import baselines  # noqa: F401  (registers the 10 baselines)
    return _REGISTRY[name_or_path]


def all_registered():
    from . import baselines  # noqa: F401
    return dict(_REGISTRY)
