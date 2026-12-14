"""Self-Excluded Boosting on top of mature engines.

The engine (LightGBM leaf-wise trees, or CatBoost oblivious trees) is used only to grow each tree's
structure from the gradients we hand it. Leaf values, the training predictions used for the next
gradients, early stopping and the predictions on extra evaluation sets are all computed here.

honest=True : gradients for tree t+1 are evaluated at F~, where every tree's contribution to
              sample i excludes i's own (g_i, h_i): -lr (G_L - g_i) / (H_L - h_i + lam).
js=True     : each leaf value is multiplied by c_L = max(0, 1 - Vhat(G_L) / G_L^2), the
              positive-part shrinkage of the leaf's gradient sum by its estimated noise
              (Vhat = n/(n-1) * sum (g_i - G/n)^2). c_L > 0 iff |t-statistic of G_L| > 1.
honest=False, js=False is plain Newton boosting with the engine's structure (control).
"""
import numpy as np

EPS = 1e-12


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class _Base:
    def __init__(self, task, honest=True, js=False, learning_rate=0.1, reg_lambda=0.0, max_rounds=1000,
                 patience=30, seed=0):
        self.task, self.honest, self.js = task, honest, js
        self.lr, self.lam = float(learning_rate), float(reg_lambda)
        self.max_rounds, self.patience, self.seed = max_rounds, patience, seed

    # ---- loss pieces ----
    def _grad(self, F, y):
        if self.task == "reg":
            return F - y, np.ones_like(F)
        p = _sig(F)
        return p - y, np.maximum(p * (1 - p), 1e-16)

    def _loss(self, F, y):
        if self.task == "reg":
            return float(np.sqrt(np.mean((F - y) ** 2)))
        p = np.clip(_sig(F), 1e-15, 1 - 1e-15)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def _base(self, y):
        if self.task == "reg":
            return float(np.mean(y))
        m = float(np.clip(np.mean(y), 1e-6, 1 - 1e-6))
        return float(np.log(m / (1 - m)))

    # ---- one boosting step given the leaf assignment of the training rows ----
    def _leaf_values(self, leaf, g, h):
        L = int(leaf.max()) + 1
        G = np.bincount(leaf, g, L)
        H = np.bincount(leaf, h, L)
        N = np.bincount(leaf, None, L)
        v = -self.lr * G / np.maximum(H + self.lam, EPS)
        c = np.ones(L)
        if self.js:
            S2 = np.bincount(leaf, g * g, L)
            ss = np.maximum(S2 - G * G / np.maximum(N, 1), 0.0)  # sum (g - G/n)^2
            V = np.where(N > 1, N / np.maximum(N - 1, 1) * ss, 0.0)
            c = np.where(G * G > 0, np.clip(1.0 - V / np.maximum(G * G, EPS), 0.0, 1.0), 0.0)
            v = v * c
        return v, c, G, H

    def _update_train(self, leaf, g, h, v, c, G, H):
        self.F_in += v[leaf]
        if self.honest:
            den = np.maximum(H[leaf] - h + self.lam, EPS)
            self.F_til += c[leaf] * (-self.lr * (G[leaf] - g) / den)

    def _F_for_grad(self):
        return self.F_til if self.honest else self.F_in


class SEBLightGBM(_Base):
    """LightGBM grows the trees (custom objective); leaves and honest predictions are ours."""

    def __init__(self, task, num_leaves=31, min_child_samples=20, **kw):
        super().__init__(task, **kw)
        self.num_leaves, self.mcs = num_leaves, min_child_samples

    def fit(self, Xf, yf, Xe, ye, extra=()):
        import lightgbm as lgb
        yf = np.asarray(yf, float)
        ye = np.asarray(ye, float)
        n = len(yf)
        self.base_ = self._base(yf)
        self.F_in = np.full(n, self.base_)
        self.F_til = self.F_in.copy()
        Fe = np.full(len(ye), self.base_)
        Fx = [np.full(len(X), self.base_) for X in extra]
        st = {"g": None, "h": None}

        def fobj(preds, ds):
            g, h = self._grad(self._F_for_grad(), yf)
            st["g"], st["h"] = g, h
            return g, h

        params = dict(objective=fobj, learning_rate=self.lr, num_leaves=self.num_leaves,
                      min_data_in_leaf=self.mcs, min_sum_hessian_in_leaf=1e-3, lambda_l2=self.lam,
                      verbose=-1, seed=self.seed, num_threads=1)
        best = {"loss": np.inf, "it": 0, "extra": [f.copy() for f in Fx]}
        self.values_ = []

        def cb(env):
            b, it = env.model, env.iteration
            leaf = b.predict(Xf, pred_leaf=True, start_iteration=it, num_iteration=1).astype(np.int64).ravel()
            v, c, G, H = self._leaf_values(leaf, st["g"], st["h"])
            self.values_.append(v)
            self._update_train(leaf, st["g"], st["h"], v, c, G, H)
            le = b.predict(Xe, pred_leaf=True, start_iteration=it, num_iteration=1).astype(np.int64).ravel()
            Fe[:] += v[le]
            for X, F in zip(extra, Fx):
                F += v[b.predict(X, pred_leaf=True, start_iteration=it, num_iteration=1).astype(np.int64).ravel()]
            loss = self._loss(Fe, ye)
            if loss < best["loss"]:
                best.update(loss=loss, it=it + 1, extra=[f.copy() for f in Fx])
            elif it + 1 - best["it"] >= self.patience:
                raise lgb.callback.EarlyStopException(best["it"], [])

        ds = lgb.Dataset(Xf, yf, init_score=np.full(n, self.base_), params={"verbose": -1})
        try:
            self.booster_ = lgb.train(params, ds, num_boost_round=self.max_rounds, callbacks=[cb])
        except lgb.callback.EarlyStopException:
            pass
        self.best_iter_, self.es_loss_ = best["it"], best["loss"]
        self.extra_raw_ = best["extra"]
        return self

    def predict_raw(self, X):
        T = self.best_iter_
        if T == 0:
            return np.full(len(X), self.base_)
        leaves = self.booster_.predict(X, pred_leaf=True, num_iteration=T).astype(np.int64).reshape(len(X), -1)
        return self.base_ + sum(self.values_[t][leaves[:, t]] for t in range(T))


class SEBCatBoost(_Base):
    """CatBoost grows one oblivious tree per round from the baseline we give it (its default
    split scoring, MVS sampling and random strength); leaves and honest predictions are ours."""

    def __init__(self, task, depth=6, **kw):
        super().__init__(task, **kw)
        self.depth = depth

    def fit(self, Xf, yf, Xe, ye, extra=()):
        from catboost import CatBoostClassifier, CatBoostRegressor, Pool
        yf = np.asarray(yf, float)
        ye = np.asarray(ye, float)
        n = len(yf)
        self.base_ = self._base(yf)
        self.F_in = np.full(n, self.base_)
        self.F_til = self.F_in.copy()
        Fe = np.full(len(ye), self.base_)
        Fx = [np.full(len(X), self.base_) for X in extra]
        best = {"loss": np.inf, "it": 0, "extra": [f.copy() for f in Fx]}
        M = CatBoostRegressor if self.task == "reg" else CatBoostClassifier
        pool = Pool(Xf, yf.astype(int) if self.task == "clf" else yf, baseline=self.F_in.copy())
        self.models_, self.values_ = [], []
        for t in range(self.max_rounds):
            Fg = self._F_for_grad()
            g, h = self._grad(Fg, yf)
            pool.set_baseline(Fg.copy())
            m = M(iterations=1, depth=self.depth, learning_rate=self.lr, l2_leaf_reg=self.lam,
                  random_seed=self.seed * 100003 + t, thread_count=1, verbose=0, allow_writing_files=False)
            m.fit(pool)
            leaf = m.calc_leaf_indexes(Xf)[:, 0].astype(np.int64)
            v, c, G, H = self._leaf_values(leaf, g, h)
            if len(v) < 2 ** self.depth:
                v = np.concatenate([v, np.zeros(2 ** self.depth - len(v))])
                c = np.concatenate([c, np.zeros(2 ** self.depth - len(c))])
                G = np.concatenate([G, np.zeros(2 ** self.depth - len(G))])
                H = np.concatenate([H, np.zeros(2 ** self.depth - len(H))])
            self.models_.append(m)
            self.values_.append(v)
            self._update_train(leaf, g, h, v, c, G, H)
            Fe += v[m.calc_leaf_indexes(Xe)[:, 0].astype(np.int64)]
            for X, F in zip(extra, Fx):
                F += v[m.calc_leaf_indexes(X)[:, 0].astype(np.int64)]
            loss = self._loss(Fe, ye)
            if loss < best["loss"]:
                best.update(loss=loss, it=t + 1, extra=[f.copy() for f in Fx])
            elif t + 1 - best["it"] >= self.patience:
                break
        self.best_iter_, self.es_loss_ = best["it"], best["loss"]
        self.extra_raw_ = best["extra"]
        self.models_ = self.models_[: self.best_iter_]
        return self

    def predict_raw(self, X):
        F = np.full(len(X), self.base_)
        for m, v in zip(self.models_, self.values_):
            F += v[m.calc_leaf_indexes(X)[:, 0].astype(np.int64)]
        return F
