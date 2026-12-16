"""R2SL regressor (spec section 3). Order is fixed: split -> B0 standardize/backbone/bank -> A,B scores ->
freeze candidates on A+B -> read C once -> select. No fit happens after C is read (self.trace_ records it)."""
import time

import numpy as np

from . import screening
from .backbone import RidgeBackbone
from .certify import certify, explore_select
from .config import MODES, VARIANTS
from .diagnostics import candidate_hash
from .features import fit_bank, midrank
from .operators import freeze_candidates
from .splits import split_hash, split_indices


class R2SLRegressor:
    def __init__(self, seed=0, backbone_factory=None, mode="strict", variant="full"):
        self.seed, self.backbone_factory, self.mode, self.variant = seed, backbone_factory, mode, variant

    def _log(self, event):
        self.trace_.append(event)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if (X.ndim != 2 or X.shape[1] == 0 or y.shape != (len(X),) or not np.isfinite(X).all()
                or not np.isfinite(y).all()):
            raise ValueError("invalid input")
        if self.mode not in MODES or self.variant not in VARIANTS:
            raise ValueError("invalid mode or variant")
        t_start = time.perf_counter()
        self.trace_ = []
        ids = split_indices(len(X), self.seed)
        i, a, b, c = (ids[s] for s in ("B0", "A", "B", "C"))
        self.split_hash_ = split_hash(ids)
        self.n_parts_ = {k: len(v) for k, v in ids.items()}
        self.mu_ = float(y[i].mean())
        self.sigma_ = max(float(y[i].std()), 1e-12)
        t = (y - self.mu_) / self.sigma_
        self.base_ = self.backbone_factory() if self.backbone_factory else RidgeBackbone()
        self._log("fit_backbone")
        self.base_.fit(X[i], t[i], self.mu_, self.sigma_)
        self._log("fit_bank")
        self.sorted_, bank, self.skipped_groups_ = fit_bank(X[i], self.seed)
        p = np.r_[a, b]
        up, u0 = midrank(X[p], self.sorted_), midrank(X[i], self.sorted_)
        rp = t[p] - self.base_.predict(X[p])
        self._log("score")
        scores, cols = screening.score_groups(bank, X[i], u0, X[p], up, rp, len(a),
                                              single=(self.variant == "single"))
        chosen = screening.choose(scores, self.variant, self.seed)
        self.scores_, self.chosen_ = scores, chosen
        self.group_p_ = {g.key: g.p for g in bank}
        self.bank_ = bank
        self.selected_, self.gamma_, self.group_, self.w_, self.certificate_ = None, 0.0, None, None, []
        self.reason_ = "no eligible group (no positive score)" if not chosen else None
        self._log("freeze")
        frozen = freeze_candidates(chosen, cols, rp)
        self.n_candidates_ = len(frozen)
        self.candidate_hash_ = candidate_hash(self.seed, self.variant, self.mode, X[i], t[i], X[p], rp,
                                              self.base_.predict(X[i]), frozen, u0)
        self.fit_time_s_ = time.perf_counter() - t_start
        if not frozen:
            return self
        self._log("read_C")
        uc, bpred = midrank(X[c], self.sorted_), self.base_.predict(X[c])
        preds = [(key, bpred + key[1] * (g.transform(X[c], uc) @ w)) for key, (g, w) in sorted(frozen.items())]
        if self.mode == "strict":
            sel, self.certificate_ = certify(t[c], bpred, preds)
        else:
            sel, self.certificate_ = explore_select(t[c], bpred, preds)
        self._log("select")
        if sel is not None:
            self.selected_, self.gamma_ = sel, sel[1]
            self.group_, self.w_ = frozen[sel]
            self.reason_ = "certified" if self.mode == "strict" else "best raw gain on C"
        else:
            self.reason_ = "no positive LCB (abstain)" if self.mode == "strict" else "no positive raw gain on C"
        self.fit_time_s_ = time.perf_counter() - t_start
        return self

    def predict_std(self, X):
        """Prediction on the B0-standardized scale."""
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[1] != self.sorted_.shape[1] or not np.isfinite(X).all():
            raise ValueError("invalid prediction input")
        pred = self.base_.predict(X)
        if self.gamma_:
            pred = pred + self.gamma_ * (self.group_.transform(X, midrank(X, self.sorted_)) @ self.w_)
        return pred

    def predict_base(self, X):
        return self.mu_ + self.sigma_ * self.base_.predict(np.asarray(X, float))

    def predict(self, X):
        return self.mu_ + self.sigma_ * self.predict_std(X)

    def extra_info(self):
        return dict(scores=self.scores_, chosen=self.chosen_, selected=self.selected_, gamma=self.gamma_,
                    mode=self.mode, variant=self.variant, reason=self.reason_, n_candidates=self.n_candidates_,
                    certificate=self.certificate_, split_hash=self.split_hash_, candidate_hash=self.candidate_hash_,
                    group_p=self.group_p_, skipped_groups=self.skipped_groups_, n_parts=self.n_parts_)
