"""GRAFT plug-in (round 9). Grid = the 8 CatBoost baseline configurations; GRAFT only adds the gated correction.

    python -m benchmark.run --algos benchmark.plugins.graft_plugin:GRAFT --out benchmark/results/round9/graft.jsonl

Ablations (docs/graft_experiment_plan.md): GRAFT_NOGATE (gamma = 1), GRAFT_INSAMPLE (residuals of the full model
on its own training rows instead of cross-fitted ones).
"""
from benchmark.plugins._common import CATBOOST_GRID
from benchmark.registry import Algorithm
from graft.model import GRAFTModel

_FIXED = {"base": "CatBoost (8 baseline configurations)", "kernel": "infinite random oblivious forest, rank space",
          "R": 8, "hyper_rows": 1500, "folds": 5, "gate": "LOO", "max_rounds": 1000, "early_stopping_patience": 30}

GRAFT = Algorithm(
    name="GRAFT", family="Gradient boosting + GP (mới)", grid=CATBOOST_GRID,
    make=lambda cfg, task, seed: GRAFTModel(task=task, seed=seed, cfg=cfg),
    description="CatBoost + hiệu chỉnh bằng trung bình hậu nghiệm của rừng ngẫu nhiên vô hạn trên phần dư chéo, có cổng LOO.",
    fixed_params=_FIXED)

GRAFT_NOGATE = Algorithm(
    name="GRAFT_NOGATE", family="Ablation (GRAFT)", grid=CATBOOST_GRID,
    make=lambda cfg, task, seed: GRAFTModel(task=task, seed=seed, cfg=cfg, gate="none"),
    description="GRAFT không có cổng LOO (gamma = 1).", fixed_params={**_FIXED, "gate": "none"})

GRAFT_INSAMPLE = Algorithm(
    name="GRAFT_INSAMPLE", family="Ablation (GRAFT)", grid=CATBOOST_GRID,
    make=lambda cfg, task, seed: GRAFTModel(task=task, seed=seed, cfg=cfg, residuals="insample"),
    description="GRAFT với phần dư trong mẫu thay cho phần dư chéo.", fixed_params={**_FIXED, "residuals": "in-sample"})

GRAFT_ZERO = Algorithm(
    name="GRAFT_ZERO", family="Kiểm tra (GRAFT)", grid=CATBOOST_GRID,
    make=lambda cfg, task, seed: GRAFTModel(task=task, seed=seed, cfg=cfg, gate="zero"),
    description="Kiểm tra G0: gamma = 0 phải cho lại đúng CatBoost baseline.", fixed_params={**_FIXED, "gate": "zero"})

GRAFT_SURE = Algorithm(
    name="GRAFT_SURE", family="Ablation (GRAFT)", grid=CATBOOST_GRID,
    make=lambda cfg, task, seed: GRAFTModel(task=task, seed=seed, cfg=cfg, gate="sure"),
    description="GRAFT với cổng SURE (giả định phương sai nhiễu đúng) thay cho cổng LOO.", fixed_params={**_FIXED, "gate": "SURE"})
