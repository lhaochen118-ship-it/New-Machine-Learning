"""MCX-CatBoost: monotone constraints chosen automatically by cross-fitting
(docs/next_directions_round4.md, section 3).

    python -m benchmark.evaluate --algo benchmark.plugins.mcx_plugin:MCX --name MCX

The spec fixes the idea but not every number, so these choices were fixed before any MCX run:
- Base: CatBoost, the same 8 configurations as the baseline; every fit uses the configuration being tried and
  early stopping on the same inner 15% split of the training rows as the CatBoost baseline.
- Cross-fitting: the remaining 85% ("fit rows") is cut into K = 3 folds (stratified for classification). For each
  fold, CatBoost is fitted on the other two folds and the partial dependence of every feature is read on up to
  500 rows of the held-out fold, at the 10 deciles (5%..95%) of that feature on the fit rows, from the raw output
  (log-odds for classification).
- Rule (a), consistent sign and monotonicity: in every fold the Spearman correlation between the grid and the
  partial dependence is >= 0.9 (increasing) or <= -0.9 (decreasing), with the same sign in all folds, and the
  partial dependence moves by at least 1% of the sd of the raw output. Features with fewer than 3 distinct grid
  values are never constrained.
- Rule (b), loss threshold: one unconstrained and one constrained fit (all features that pass (a) at once, the
  cheap variant in the spec) on the fit rows; keep the constraints only if the constrained inner loss (Logloss or
  RMSE on the inner 15% split) is at most 0.2% above the unconstrained one. Otherwise MCX returns the
  unconstrained CatBoost.
Cost: 5 CatBoost fits per configuration. The benchmark validation split is used only to choose the configuration.
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator
from sklearn.model_selection import KFold, StratifiedKFold

from benchmark.baselines import BASELINES  # noqa: F401
from benchmark.plugins._common import CATBOOST_GRID, fit_catboost, inner_split, raw
from benchmark.registry import Algorithm

N_FOLDS, N_PD_ROWS, GRID_Q = 3, 500, np.linspace(0.05, 0.95, 10)
RHO_MIN, RANGE_MIN, LOSS_TOL = 0.9, 0.01, 0.002


def partial_dependence(model, Xh, j, grid):
    Z = np.repeat(Xh[None], len(grid), 0)
    Z[:, :, j] = grid[:, None]
    return raw(model, Z.reshape(-1, Xh.shape[1])).reshape(len(grid), len(Xh)).mean(1)


def monotone_signs(task, seed, cfg, Xf, yf, Xe, ye):
    """Per feature: +1 / -1 if rule (a) passes, else 0."""
    p = Xf.shape[1]
    grids = [np.unique(np.quantile(Xf[:, j], GRID_Q)) for j in range(p)]
    cv = (StratifiedKFold if task == "clf" else KFold)(N_FOLDS, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    votes = np.zeros((N_FOLDS, p))
    for f, (a, b) in enumerate(cv.split(Xf, yf)):
        m, _, _ = fit_catboost(task, seed, cfg, Xf[a], yf[a], Xe, ye)
        Xh = Xf[b][rng.permutation(len(b))[:N_PD_ROWS]]
        scale = raw(m, Xh).std() + 1e-12
        for j in range(p):
            g = grids[j]
            if len(g) < 3:
                continue
            pd_ = partial_dependence(m, Xh, j, g)
            if pd_.max() - pd_.min() < RANGE_MIN * scale:
                continue
            r = spearmanr(g, pd_).statistic
            if r >= RHO_MIN:
                votes[f, j] = 1
            elif r <= -RHO_MIN:
                votes[f, j] = -1
    return np.where(np.all(votes == 1, 0), 1, np.where(np.all(votes == -1, 0), -1, 0)).astype(int)


class MCXModel(BaseEstimator):
    def __init__(self, task="reg", seed=0, cfg=None):
        self.task, self.seed, self.cfg = task, seed, cfg

    def fit(self, X, y):
        X = np.asarray(X, float)
        Xf, Xe, yf, ye = inner_split(X, y, self.task, self.seed)
        signs = monotone_signs(self.task, self.seed, self.cfg, Xf, yf, Xe, ye)
        free, l0, r0 = fit_catboost(self.task, self.seed, self.cfg, Xf, yf, Xe, ye)
        self.candidates_ = signs
        self.used_constraints_ = False
        self.model_, self.rounds_, self.loss_free_, self.loss_mono_ = free, r0, l0, None
        if np.any(signs != 0):
            mono, l1, r1 = fit_catboost(self.task, self.seed, self.cfg, Xf, yf, Xe, ye,
                                        monotone_constraints=[int(s) for s in signs])
            self.loss_mono_ = l1
            if l1 <= l0 * (1 + LOSS_TOL):
                self.model_, self.rounds_, self.used_constraints_ = mono, r1, True
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(np.asarray(X, float))).ravel()

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, float))

    def extra_info(self):
        s = self.candidates_
        return {"n_candidates": int((s != 0).sum()), "constraints_used": bool(self.used_constraints_),
                "n_constrained": int((s != 0).sum()) if self.used_constraints_ else 0,
                "signs": [int(v) for v in s],
                "inner_loss_free": float(self.loss_free_),
                "inner_loss_mono": None if self.loss_mono_ is None else float(self.loss_mono_)}


MCX = Algorithm(
    name="MCX", family="Gradient boosting (mới)", grid=CATBOOST_GRID,
    make=lambda cfg, task, seed: MCXModel(task=task, seed=seed, cfg=cfg),
    description="MCX-CatBoost: tự chọn ràng buộc đơn điệu bằng cross-fitting 3 fold, giữ nếu loss trong không tăng quá 0.2%.",
    fixed_params={"base": "CatBoost", "folds": N_FOLDS, "pd_rows": N_PD_ROWS, "pd_grid": "10 phân vị 5%..95%",
                  "spearman_min": RHO_MIN, "pd_range_min_sd": RANGE_MIN, "loss_tolerance": LOSS_TOL,
                  "max_rounds": 1000, "early_stopping_patience": 30, "early_stopping_split": 0.15})
