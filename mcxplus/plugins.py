"""The five MCX upgrades as benchmark plug-ins (docs/mcx_upgrade_plan.md).

    python -m benchmark.run --algos mcxplus.plugins:MCXG --out ...     (same for MCXS, MCXP, MCXT, MCXE)

MCXF  control: the original MCX, only with CatBoost's automatic model shrinkage switched off (see core).
MCXG  (1) greedy: MCX candidates (rule a), constraints added one at a time, each must pass the inner-loss check.
MCXS  (2) soft: monotonicity hints. Violating pairs of virtual points get pseudo-targets (their mean), weight lambda.
MCXP  (3) shapes: monotone on a quantile sub-range, or one peak / one valley, by clip-feature reparametrisation,
          added greedily as in MCXG.
MCXT  (4) test: candidates from a p-value test on cross-fitted ICE curves, then MCX's all-at-once loss check.
MCXE  (5) EGA + MCX: EGA's 3 EGOP columns are the only candidates, added greedily as in MCXG.
"""
import time

import numpy as np
from sklearn.base import BaseEstimator

from benchmark.baselines import BASELINES  # noqa: F401
from benchmark.plugins import ega_plugin, mcx_plugin
from benchmark.plugins._common import CATBOOST_GRID, catboost, fingerprint, fit_catboost, inner_split, raw
from benchmark.registry import Algorithm
from mcxplus import core

SOFT_CFGS = [CATBOOST_GRID[2], CATBOOST_GRID[6]]  # the two configurations the CatBoost baseline picks most often
SOFT_LAMBDAS = [0.0, 0.1, 0.5, 2.0]
SOFT_GRID = [dict(cfg, mono_lambda=l) for cfg in SOFT_CFGS for l in SOFT_LAMBDAS]
N_PAIRS = 400
_FREE = {}


def fit_weighted(task, seed, cfg, X, y, w, Xe, ye, soft_clf=False):
    extra = dict(loss_function="CrossEntropy") if soft_clf else {}
    m = catboost(task, seed, cfg, **extra)
    m.fit(X, y, sample_weight=w, eval_set=(Xe, ye), early_stopping_rounds=30)
    return m, float(list(m.get_best_score()["validation"].values())[0]), int(m.get_best_iteration()) + 1


class MCXPlus(BaseEstimator):
    def __init__(self, mode="G", task="reg", seed=0, cfg=None):
        self.mode, self.task, self.seed, self.cfg = mode, task, seed, cfg

    # ---------------------------------------------------------------- helpers
    def _prep(self, X):
        X = np.asarray(X, float)
        if self.mode == "E":
            return np.hstack([X, ((X - self.mu_) / self.sd_) @ self.V_])
        if self.mode == "P":
            return core.transform(X, self.specs_)[0]
        return X

    def fit(self, X, y):
        X = np.asarray(X, float)
        t_setup, cached = 0.0, True
        if self.mode == "E":
            d, c = ega_plugin.seed_and_directions(X, y, self.task, self.seed)
            self.mu_, self.sd_, self.V_ = d["mu"], d["sd"], d["V"]
            t_setup += d["seed_time"]; cached &= c
            X = np.hstack([X, ((X - self.mu_) / self.sd_) @ self.V_])
        Xf, Xe, yf, ye = inner_split(X, y, self.task, self.seed)
        ref, c = (None, True) if self.mode == "F" else core.crossfit_ice(self.task, self.seed, Xf, yf, Xe, ye, tag=self.mode == "E" and "ega" or "")
        t_setup += ref["time"] if ref else 0.0; cached &= c
        self.setup_time_s_, self.setup_cached_ = t_setup, cached
        p = X.shape[1]
        cfg = {k: v for k, v in self.cfg.items() if k != "mono_lambda"}
        self.specs_, self.signs_, self.info_ = {}, np.zeros(p, int), {}
        getattr(self, "_fit_" + self.mode)(cfg, p, ref, Xf, yf, Xe, ye)
        return self

    def _mono_fit(self, cfg, Xf, yf, Xe, ye, signs):
        if not np.any(signs):
            return fit_catboost(self.task, self.seed, cfg, Xf, yf, Xe, ye)
        return fit_catboost(self.task, self.seed, cfg, Xf, yf, Xe, ye, monotone_constraints=[int(s) for s in signs],
                            model_shrink_rate=0.0)

    def _greedy_cols(self, cfg, p, cands, Xf, yf, Xe, ye):
        order = [j for j, s, st in sorted(cands, key=lambda c: -c[2])]
        sign = {j: s for j, s, st in cands}

        def fit_with(S):
            sg = np.zeros(p, int)
            for j in S:
                sg[j] = sign[j]
            return self._mono_fit(cfg, Xf, yf, Xe, ye, sg)

        (m, l, r, S), l0, tried = core.greedy(self.task, self.seed, cfg, Xf, yf, Xe, ye, order, fit_with)
        self.model_, self.rounds_ = m, r
        for j in S:
            self.signs_[j] = sign[j]
        self.info_ = dict(n_candidates=len(cands), n_constrained=len(S), constrained=[int(j) for j in S],
                          inner_loss_free=float(l0), inner_loss_final=float(l),
                          tried=[[int(j), v] for j, v in tried])

    # ---------------------------------------------------------------- the five directions
    def _fit_G(self, cfg, p, ref, Xf, yf, Xe, ye):
        cands = [(j,) + core.rule_a(ref, j) for j in range(p)]
        self._greedy_cols(cfg, p, [c for c in cands if c[1]], Xf, yf, Xe, ye)

    def _fit_E(self, cfg, p, ref, Xf, yf, Xe, ye):
        k = self.V_.shape[1]
        cands = [(j,) + core.rule_a(ref, j) for j in range(p - k, p)]
        self._greedy_cols(cfg, p, [c for c in cands if c[1]], Xf, yf, Xe, ye)

    def _fit_T(self, cfg, p, ref, Xf, yf, Xe, ye):
        res = [core.ice_test(ref, j) for j in range(p)]
        signs = np.array([r[0] for r in res], int)
        free, l0, r0 = fit_catboost(self.task, self.seed, cfg, Xf, yf, Xe, ye)
        self.model_, self.rounds_, l1, used = free, r0, None, False
        if np.any(signs):
            mono, l1, r1 = self._mono_fit(cfg, Xf, yf, Xe, ye, signs)
            if l1 <= l0 * (1 + core.LOSS_TOL):
                self.model_, self.rounds_, used = mono, r1, True
        if used:
            self.signs_ = signs
        self.info_ = dict(n_candidates=int((signs != 0).sum()), n_constrained=int((signs != 0).sum()) if used else 0,
                          candidate_signs=[int(s) for s in signs], inner_loss_free=float(l0),
                          inner_loss_mono=None if l1 is None else float(l1),
                          p_viol_min=float(min(r[3] for r in res)))

    def _fit_F(self, cfg, p, ref, Xf, yf, Xe, ye):
        signs = mcx_plugin.monotone_signs(self.task, self.seed, cfg, Xf, yf, Xe, ye)
        free, l0, r0 = fit_catboost(self.task, self.seed, cfg, Xf, yf, Xe, ye)
        self.model_, self.rounds_, l1, used = free, r0, None, False
        if np.any(signs):
            mono, l1, r1 = self._mono_fit(cfg, Xf, yf, Xe, ye, signs)
            if l1 <= l0 * (1 + core.LOSS_TOL):
                self.model_, self.rounds_, used = mono, r1, True
        if used:
            self.signs_ = signs
        self.info_ = dict(n_candidates=int((signs != 0).sum()), n_constrained=int((signs != 0).sum()) if used else 0,
                          inner_loss_free=float(l0), inner_loss_mono=None if l1 is None else float(l1))

    def _fit_P(self, cfg, p, ref, Xf, yf, Xe, ye):
        shapes = {j: core.shape_of(ref, j) for j in range(p)}
        shapes = {j: s for j, s in shapes.items() if s}
        order = sorted(shapes, key=lambda j: -shapes[j]["strength"])

        def fit_with(S):
            sp = {j: shapes[j] for j in S}
            A, cons = core.transform(Xf, sp)
            B, _ = core.transform(Xe, sp)
            if not any(cons):
                return fit_catboost(self.task, self.seed, cfg, A, yf, B, ye)
            return fit_catboost(self.task, self.seed, cfg, A, yf, B, ye, monotone_constraints=cons, model_shrink_rate=0.0)

        (m, l, r, S), l0, tried = core.greedy(self.task, self.seed, cfg, Xf, yf, Xe, ye, order, fit_with)
        self.model_, self.rounds_ = m, r
        self.specs_ = {j: shapes[j] for j in S}
        kinds = lambda js: {k: int(sum(shapes[j]["kind"] == k for j in js)) for k in ("mono", "peak", "valley")}
        partial = lambda js: sum(shapes[j]["kind"] == "mono" and (shapes[j]["lo"] > ref["grids"][j][0] or
                                                                  shapes[j]["hi"] < ref["grids"][j][-1]) for j in js)
        self.info_ = dict(n_candidates=len(shapes), n_constrained=len(S), constrained=[int(j) for j in S],
                          candidate_kinds=kinds(shapes), constrained_kinds=kinds(S),
                          n_partial_candidates=int(partial(shapes)), n_partial_constrained=int(partial(S)),
                          inner_loss_free=float(l0), inner_loss_final=float(l), tried=[[int(j), v] for j, v in tried])

    def _fit_S(self, cfg, p, ref, Xf, yf, Xe, ye):
        lam = float(self.cfg["mono_lambda"])
        cands = sorted([(j,) + core.rule_a(ref, j) for j in range(p)], key=lambda c: -c[2])
        cands = [c for c in cands if c[1]][:core.MAX_CAND]
        key = fingerprint(Xf, yf, extra=f"{self.task}|{self.seed}|{sorted(cfg.items())}")
        if key not in _FREE:
            _FREE[key] = fit_catboost(self.task, self.seed, cfg, Xf, yf, Xe, ye)
        free, l0, r0 = _FREE[key]
        self.model_, self.rounds_ = free, r0
        self.info_ = dict(n_candidates=len(cands), mono_lambda=lam, n_pseudo=0, inner_loss_free=float(l0))
        if lam == 0 or not cands:
            return
        rng = np.random.default_rng(self.seed + 17)
        PX, PT, n_pairs = [], [], 0
        for j, s, _ in cands:
            idx = rng.integers(0, len(Xf), N_PAIRS)
            u, v = Xf[rng.integers(0, len(Xf), N_PAIRS), j], Xf[rng.integers(0, len(Xf), N_PAIRS), j]
            lo, hi = np.minimum(u, v), np.maximum(u, v)
            keep = lo < hi
            A, B = Xf[idx[keep]].copy(), Xf[idx[keep]].copy()
            A[:, j], B[:, j] = lo[keep], hi[keep]
            n_pairs += int(keep.sum())
            fa, fb = raw(free, A), raw(free, B)
            bad = s * (fa - fb) > 0
            mid = (fa[bad] + fb[bad]) / 2
            PX += [A[bad], B[bad]]
            PT += [mid, mid]
        PX, PT = np.vstack(PX), np.concatenate(PT)
        self.info_["n_pseudo"] = int(len(PT))
        if len(PT) == 0:
            return
        if self.task == "clf":
            PT = 1 / (1 + np.exp(-PT))
        w = np.concatenate([np.ones(len(yf)), np.full(len(PT), lam * len(yf) / max(2 * n_pairs, 1))])
        m, l1, r1 = fit_weighted(self.task, self.seed, cfg, np.vstack([Xf, PX]),
                                 np.concatenate([np.asarray(yf, float), PT]), w, Xe, ye, soft_clf=self.task == "clf")
        self.model_, self.rounds_ = m, r1
        self.info_["inner_loss_soft"] = float(l1)

    # ---------------------------------------------------------------- prediction
    def predict(self, X):
        P = self._prep(X)
        if self.task == "clf":
            return (np.asarray(self.model_.predict_proba(P))[:, 1] >= 0.5).astype(int)
        return np.asarray(self.model_.predict(P)).ravel()

    def predict_proba(self, X):
        return self.model_.predict_proba(self._prep(X))

    def extra_info(self):
        out = dict(self.info_)
        out["signs"] = [int(v) for v in self.signs_]
        if self.specs_:
            out["shapes"] = {int(j): {k: (float(v) if not isinstance(v, str) else v) for k, v in s.items()}
                             for j, s in self.specs_.items()}
        return out


def _algo(mode, name, desc, grid=CATBOOST_GRID, **fixed):
    return Algorithm(name=name, family="Gradient boosting (MCX+)", grid=grid, description=desc,
                     make=lambda cfg, task, seed: MCXPlus(mode=mode, task=task, seed=seed, cfg=cfg),
                     fixed_params=dict(base="CatBoost", reference_cfg=str(core.REF_CFG), folds=core.N_FOLDS,
                                       ice_rows=core.N_ICE_ROWS, grid="20 phân vị 2.5%..97.5%",
                                       loss_tolerance=core.LOSS_TOL, max_candidates=core.MAX_CAND, **fixed))


MCXF = _algo("F", "MCX-F", "Đối chứng: MCX gốc, chỉ tắt model_shrink_rate mà CatBoost tự bật khi có ràng buộc.")
MCXG = _algo("G", "MCX-G", "MCX chọn tham lam: thêm từng ràng buộc, mỗi cái phải qua kiểm tra loss trong.")
MCXT = _algo("T", "MCX-T", "MCX với kiểm định có p-value trên đường ICE cross-fit thay ngưỡng Spearman 0.9.",
             p_trend=core.P_TREND, p_violation=core.P_VIOL)
MCXP = _algo("P", "MCX-P", "MCX hình dạng: đơn điệu trên một khoảng phân vị, hoặc một đỉnh / một đáy, chọn tham lam.")
MCXE = _algo("E", "MCX-E", "EGA + MCX: ràng buộc đơn điệu trên 3 cột EGOP của EGA, chọn tham lam.")
MCXS = _algo("S", "MCX-S", "MCX mềm: monotonicity hints, phạt vi phạm bằng điểm ảo, lambda chọn trong lưới 8 cấu hình.",
             grid=SOFT_GRID, n_pairs_per_feature=N_PAIRS, lambdas=str(SOFT_LAMBDAS))


# ---------------------------------------------------------------- MCX* (theory-driven rule, docs/mcx_theory.md)
from mcxplus import oracle  # noqa: E402


class MCXStar(MCXPlus):
    """mode 'O': original features; mode 'OE': EGA features (original + 3 EGOP columns), all columns are candidates."""

    def fit(self, X, y):
        X = np.asarray(X, float)
        t_setup, cached = 0.0, True
        if self.mode == "OE":
            d, c = ega_plugin.seed_and_directions(X, y, self.task, self.seed)
            self.mu_, self.sd_, self.V_ = d["mu"], d["sd"], d["V"]
            t_setup += d["seed_time"]; cached &= c
            X = np.hstack([X, ((X - self.mu_) / self.sd_) @ self.V_])
        Xf, Xe, yf, ye = inner_split(X, y, self.task, self.seed)
        p = X.shape[1]
        ref, c = oracle.common_ice(self.task, self.seed, Xf, yf, Xe, ye, list(range(p)), tag=self.mode)
        t_setup += ref["time"]; cached &= c
        self.setup_time_s_, self.setup_cached_ = t_setup, cached
        sel = oracle.select(ref, range(p))
        signs = np.array([sel[j][0] for j in range(p)], int)
        self.model_, l, self.rounds_ = self._mono_fit(self.cfg, Xf, yf, Xe, ye, signs)
        self.signs_, self.specs_ = signs, {}
        self.info_ = dict(n_constrained=int((signs != 0).sum()), inner_loss=float(l),
                          z=[None if not np.isfinite(sel[j][1]) else round(sel[j][1], 3) for j in range(p)])
        return self

    def _prep(self, X):
        X = np.asarray(X, float)
        if self.mode == "OE":
            return np.hstack([X, ((X - self.mu_) / self.sd_) @ self.V_])
        return X


def _star(mode, name, desc):
    return Algorithm(name=name, family="Gradient boosting (MCX*)", grid=CATBOOST_GRID, description=desc,
                     make=lambda cfg, task, seed: MCXStar(mode=mode, task=task, seed=seed, cfg=cfg),
                     fixed_params=dict(base="CatBoost", reference_cfg=str(core.REF_CFG), folds=core.N_FOLDS,
                                       ice_rows=core.N_ICE_ROWS, z_max=oracle.Z_MAX, model_shrink_rate=0.0))


MCXO = _star("O", "MCX*", "MCX*: ràng buộc mọi cột có độ không đơn điệu ICE ≤ 2 lần mức do nhiễu (quy tắc oracle).")
MCXOE = _star("OE", "MCX*-E", "MCX* trên đặc trưng EGA (gốc + 3 cột EGOP).")


# ---------------------------------------------------------------- MCX-R (post-hoc rearrangement, docs/mcx_theory.md)
from scipy.stats import t as _t  # noqa: E402

from mcxplus import rearrange as RA  # noqa: E402

R_ALPHA = None  # dev change (seed 0): keep a column only if the paired inner loss does not rise at all


class MCXR(MCXPlus):
    def fit(self, X, y):
        X = np.asarray(X, float)
        Xf, Xe, yf, ye = inner_split(X, y, self.task, self.seed)
        ref, c = core.crossfit_ice(self.task, self.seed, Xf, yf, Xe, ye)
        self.setup_time_s_, self.setup_cached_ = ref["time"], c
        p = X.shape[1]
        self.model_, l0, self.rounds_ = fit_catboost(self.task, self.seed, self.cfg, Xf, yf, Xe, ye)
        cands = sorted([(j,) + core.rule_a(ref, j) for j in range(p)], key=lambda c: -c[2])
        cands = [c for c in cands if c[1]][:core.MAX_CAND]
        ye_ = np.asarray(ye, float)
        rawf = lambda Z: raw(self.model_, Z)
        base = RA.pointwise_loss(self.task, ye_, rawf(Xe))
        self.specs_r_, tried = [], []
        cur = base
        for j, s, _ in cands:
            if len(self.specs_r_) >= RA.MAX_K:
                break
            spec = self.specs_r_ + [(j, s, RA.grid_of(Xf[:, j]))]
            new = RA.pointwise_loss(self.task, ye_, RA.rearranged_raw(rawf, Xe, spec))
            d = new - cur
            se = d.std(ddof=1) / np.sqrt(len(d)) + 1e-18
            pval = 1 - _t.cdf(d.mean() / se, len(d) - 1)   # H0: no increase in loss
            tried.append([int(j), float(d.mean()), float(pval)])
            if d.mean() <= 0:
                self.specs_r_, cur = spec, new
        self.signs_ = np.zeros(p, int)
        for j, s, _ in self.specs_r_:
            self.signs_[j] = s
        self.info_ = dict(n_candidates=len(cands), n_constrained=len(self.specs_r_), tried=tried,
                          inner_loss_raw=float(base.mean()), inner_loss_final=float(cur.mean()))
        return self

    def extra_info(self):
        return dict(self.info_, signs=[int(v) for v in self.signs_])

    def _raw(self, X):
        X = np.asarray(X, float)
        return RA.rearranged_raw(lambda Z: raw(self.model_, Z), X, self.specs_r_)

    def predict(self, X):
        r = self._raw(X)
        if self.task == "clf":
            return (r >= 0).astype(int)
        return r

    def predict_proba(self, X):
        p1 = 1 / (1 + np.exp(-self._raw(X)))
        return np.column_stack([1 - p1, p1])


MCXRA = Algorithm(name="MCX-R", family="Gradient boosting (MCX*)", grid=CATBOOST_GRID,
                  description="MCX-R: sắp xếp lại (rearrangement) mô hình CatBoost đã fit theo tối đa 2 cột đơn điệu, "
                              "giữ cột nếu loss trong theo cặp không tăng.",
                  make=lambda cfg, task, seed: MCXR(mode="R", task=task, seed=seed, cfg=cfg),
                  fixed_params=dict(base="CatBoost", grid_points=RA.G_GRID, max_columns=RA.MAX_K, alpha=R_ALPHA))
