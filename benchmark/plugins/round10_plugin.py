"""Round 10 plug-ins (docs/round10_plan.md). Every grid is the 8 configurations of its base model, as in round 9.

    python -m benchmark.run --algos benchmark.plugins.round10_plugin:GRAFT_FAST --datasets ... --out ...
"""
import numpy as np
from sklearn.base import BaseEstimator

from benchmark.baselines import ES_FRAC, ES_PATIENCE, ES_ROUNDS
from benchmark.plugins._common import CATBOOST_GRID, inner_split
from benchmark.registry import Algorithm
from graft.variants import LGBM_GRID, XGB_GRID, GRAFTX


def _graftx(**kw):
    return lambda cfg, task, seed: GRAFTX(task=task, seed=seed, cfg=cfg, **kw)


def _alg(name, family, desc, grid=CATBOOST_GRID, tasks=("clf", "reg"), **kw):
    return Algorithm(name=name, family=family, grid=grid, make=_graftx(**kw), description=desc,
                     fixed_params={k: str(v) for k, v in kw.items()}, tasks=tasks)


# ------------------------------------------------------------------ direction 0: ablations and baselines
GRAFT_RBF = _alg("GRAFT_RBF", "Ablation (GRAFT)", "GRAFT với nhân Gauss-ARD thay cho nhân rừng.", kernel="rbf")
GRAFT_LAPARD = _alg("GRAFT_LAPARD", "Ablation (GRAFT)", "GRAFT với nhân Laplace-ARD (Matérn-1/2) thay cho nhân rừng.",
                    kernel="matern12")
STACK_GP = _alg("STACK_GP", "Baseline (stacking)", "CatBoost + ROF-GP trộn tuyến tính trên dự báo ngoài mẫu.",
                mode="stack")

# ------------------------------------------------------------------ directions 1-5
GRAFT_FAST = _alg("GRAFT_FAST", "GRAFT (vòng 10)", "Phần dư của cấu hình 0, ML-II 500 dòng, Nyström khi nhân trơn.",
                  residuals="ref", m_fit=500, approx="auto")
GRAFT_LOOGEO = _alg("GRAFT_LOOGEO", "GRAFT (vòng 10)", "Hình học nhân chỉnh lại bằng rủi ro LOO trên phần dư.",
                    geometry="loo")
GRAFT_BF = _alg("GRAFT_BF", "GRAFT (vòng 10)", "Một vòng backfitting trung thực, giữ khi rủi ro LOO giảm.", backfit=1)
GRAFT_LGBM = _alg("GRAFT_LGBM", "GRAFT (vòng 10)", "GRAFT trên LightGBM.", grid=LGBM_GRID, base="lightgbm")
GRAFT_XGB = _alg("GRAFT_XGB", "GRAFT (vòng 10)", "GRAFT trên XGBoost.", grid=XGB_GRID, base="xgboost")
# Same code as GRAFT_XGB after the raw_base fix of 2026-12-16; the new name keeps the as-run Wave 0 rows apart.
GRAFT_XGB_FIX = _alg("GRAFT_XGB_FIX", "GRAFT (vòng 10)", "GRAFT trên XGBoost (đã sửa lỗi dự báo dùng mọi cây).",
                     grid=XGB_GRID, base="xgboost")
GRAFT_LAPLACE = _alg("GRAFT_LAPLACE", "GRAFT (vòng 10)", "Phân loại: mode Laplace thay cho một bước IRLS.",
                     tasks=("clf",), laplace=True)

# amendment 2026-12-16 05:40 (Long's rule): variants of directions 1 and 5
GRAFT_FAST2 = _alg("GRAFT_FAST2", "GRAFT (vòng 10)", "Phần dư chéo của chính cấu hình, 3 fold, ML-II 500 dòng, Nyström khi nhân trơn.",
                   n_folds=3, m_fit=500, approx="auto")
GRAFT_LAPLACE2 = _alg("GRAFT_LAPLACE2", "GRAFT (vòng 10)", "Phân loại: mode Laplace, độ lớn prior chọn bằng log-evidence.",
                      tasks=("clf",), laplace=True, laplace_scales=(0.25, 0.5, 1.0, 2.0, 4.0))


# amendment 2026-12-16 06:40, direction S (after 0e): stacking and the gate cap
GRAFT_G3 = _alg("GRAFT_G3", "GRAFT (vòng 10)", "GRAFT với cổng LOO cho phép γ trong [0, 3].", gamma_max=3.0)
STACK_GP3 = _alg("STACK_GP3", "Stacking (vòng 10)", "Ghép CatBoost, GP trên y và hiệu chỉnh GP trên phần dư (LOO).",
                 mode="stack3")

# ------------------------------------------------------------------ CatBoost with more borders
class _CB(BaseEstimator):
    def __init__(self, task="reg", seed=0, cfg=None, border_count=254):
        self.task, self.seed, self.cfg, self.border_count = task, seed, cfg, border_count

    def fit(self, X, y):
        from benchmark.plugins._common import fit_catboost
        Xf, Xe, yf, ye = inner_split(X, y, self.task, self.seed)
        self.model_, _, self.rounds_ = fit_catboost(self.task, self.seed, self.cfg, Xf, yf, Xe, ye,
                                                    border_count=self.border_count)
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(X)).ravel()

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def _cb(bc):
    return Algorithm(name=f"CatBoost_B{bc}", family="Baseline (CatBoost)", grid=CATBOOST_GRID,
                     make=lambda cfg, task, seed: _CB(task, seed, cfg, bc),
                     description=f"CatBoost, border_count = {bc}.", fixed_params={"border_count": bc})


CatBoost_B1024 = _cb(1024)
CatBoost_B4096 = _cb(4096)


# ------------------------------------------------------------------ GPBoost (Sigrist 2022)
class _GPBoost(BaseEstimator):
    """Tree boosting jointly with a GP on the mid-rank coordinates: isotropic Matérn-1/2 (exponential) kernel, Vecchia
    approximation (20 neighbours), boosting rounds by early stopping on the same inner split as the other boosting
    baselines. Regression targets are standardised on the training rows (and mapped back)."""

    def __init__(self, task="reg", seed=0, cfg=None):
        self.task, self.seed, self.cfg = task, seed, cfg

    def _gp(self, U):
        import gpboost as gpb
        return gpb.GPModel(gp_coords=U, cov_function="matern", cov_fct_shape=0.5, gp_approx="vecchia",
                           num_neighbors=20, likelihood="bernoulli_logit" if self.task == "clf" else "gaussian",
                           seed=self.seed, num_parallel_threads=1)

    def fit(self, X, y):
        import gpboost as gpb
        from rofgp.core import RankMap
        self.rm_ = RankMap().fit(X)
        U = self.rm_.transform(X)
        idx = np.arange(len(y))
        jf, je, _, _ = inner_split(idx, y, self.task, self.seed)
        cfg = dict(self.cfg)
        params = dict(objective="binary" if self.task == "clf" else "regression_l2", verbose=-1, seed=self.seed,
                      num_threads=1, learning_rate=cfg["learning_rate"], num_leaves=cfg["num_leaves"],
                      min_data_in_leaf=cfg["min_child_samples"], lambda_l2=cfg["reg_lambda"])
        yy = np.asarray(y, float)
        self.mu_, self.sd_ = (0.0, 1.0) if self.task == "clf" else (yy.mean(), yy.std() or 1.0)
        yy = (yy - self.mu_) / self.sd_
        gp = self._gp(U[jf])
        gp.set_prediction_data(gp_coords_pred=U[je])
        dtr = gpb.Dataset(X[jf], yy[jf])
        dva = gpb.Dataset(X[je], yy[je], reference=dtr)
        bst = gpb.train(params=params, train_set=dtr, gp_model=gp, num_boost_round=ES_ROUNDS, valid_sets=[dva],
                        early_stopping_rounds=ES_PATIENCE, use_gp_model_for_validation=True, verbose_eval=False)
        self.rounds_ = int(bst.best_iteration) or ES_ROUNDS
        # refit on the fit part only, as the other early-stopped baselines keep their fit-part model
        self.gp_ = gp
        self.bst_ = bst
        return self

    def _pred(self, X):
        out = self.bst_.predict(data=X, gp_coords_pred=self.rm_.transform(X), predict_var=False, pred_latent=False,
                                num_iteration=self.rounds_)
        return np.asarray(out["response_mean"]).ravel() * self.sd_ + self.mu_

    def predict(self, X):
        p = self._pred(X)
        return (p > 0.5).astype(int) if self.task == "clf" else p

    def predict_proba(self, X):
        p = self._pred(X)
        return np.c_[1 - p, p]

    def extra_info(self):
        try:
            return {"cov_pars": np.asarray(self.gp_.get_cov_pars()).ravel().round(5).tolist()}
        except Exception:  # noqa: BLE001
            return {}


GPBoost = Algorithm(name="GPBoost", family="Baseline (boosting + GP)", grid=LGBM_GRID,
                    make=lambda cfg, task, seed: _GPBoost(task, seed, cfg),
                    description="GPBoost 1.8: cây + GP Matérn-1/2 đẳng hướng trên không gian hạng, xấp xỉ Vecchia.",
                    fixed_params={"cov_function": "matern (isotropic)", "shape": 0.5, "gp_approx": "vecchia",
                                  "num_neighbors": 20, "early_stopping": ES_PATIENCE, "es_split": ES_FRAC})


# amendment 2026-12-16 08:20 (round 11, docs/round11_plan.md): the GP sees at most 64 features, the base model's
# 64 most important ones when d > 64; identical to STACK_GP / GRAFT when d <= 64.
STACK_GP_C64 = _alg("STACK_GP_C64", "Baseline (stacking)", "STACK_GP; GP chỉ dùng 64 đặc trưng quan trọng nhất khi d > 64.",
                    mode="stack", gp_max_features=64)
GRAFT_C64 = _alg("GRAFT_C64", "GRAFT", "GRAFT; GP chỉ dùng 64 đặc trưng quan trọng nhất khi d > 64.",
                 gp_max_features=64)
