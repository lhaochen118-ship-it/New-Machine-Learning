"""Tiny sanity check: LightGBM with self-excluded (leave-one-out) training predictions
used for the gradients ("honest gradients") vs plain LightGBM. Same trees engine, one change."""
import numpy as np, lightgbm as lgb, sys, time
from sklearn.datasets import make_friedman1, load_diabetes, load_breast_cancer
from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor, CatBoostClassifier

def sig(z): return 1/(1+np.exp(-z))

def fit_lgb(Xtr, ytr, Xva, yva, task, honest, mdl, lr=0.05, lam=1.0, rounds=2000):
    n = len(ytr)
    base = float(np.mean(ytr)) if task=='reg' else float(np.log(ytr.mean()/(1-ytr.mean())))
    st = {'F': np.full(n, base), 'g': None, 'h': None}
    def grad(F):
        if task=='reg': return F-ytr, np.ones(n)
        p = sig(F); return p-ytr, np.maximum(p*(1-p),1e-6)
    def fobj(preds, ds):
        Fuse = st['F'] if honest else preds + base*0
        g,h = grad(Fuse); st['g'],st['h']=g,h
        return g,h
    params = dict(objective=fobj, learning_rate=lr, num_leaves=31, min_data_in_leaf=mdl,
                  min_sum_hessian_in_leaf=1e-6, lambda_l2=lam, verbose=-1, seed=0, num_threads=4,
                  feature_pre_filter=False)
    dtr = lgb.Dataset(Xtr, ytr, init_score=np.full(n, base))
    best = {'score': np.inf, 'it': 0}
    def cb(env):
        b = env.model; it = env.iteration
        leaf = b.predict(Xtr, pred_leaf=True, start_iteration=it, num_iteration=1).astype(int).ravel()
        L = leaf.max()+1
        G = np.bincount(leaf, st['g'], L); H = np.bincount(leaf, st['h'], L)
        if honest:
            out = -lr*(G[leaf]-st['g'])/np.maximum(H[leaf]-st['h']+lam, 1e-12)
            st['F'] += out
        # validation score
        fv = b.predict(Xva, raw_score=True) + base
        s = np.sqrt(np.mean((fv-yva)**2)) if task=='reg' else -np.mean(yva*np.log(sig(fv)+1e-15)+(1-yva)*np.log(1-sig(fv)+1e-15))
        if s < best['score']: best.update(score=s, it=it+1)
        if it+1 - best['it'] > 100: raise lgb.callback.EarlyStopException(best['it'], [])
    try:
        b = lgb.train(params, dtr, num_boost_round=rounds, callbacks=[cb])
    except lgb.callback.EarlyStopException:
        pass
    return b, base, best['it']

def score(task, f, y):
    if task=='reg': return np.sqrt(np.mean((f-y)**2))
    p = np.clip(sig(f),1e-15,1-1e-15); return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))

def data(name, seed):
    if name.startswith('friedman1'):
        n = int(name.split('_')[1]); X,y = make_friedman1(n_samples=n, noise=1.0, random_state=seed); return X,y,'reg'
    if name=='diabetes': X,y = load_diabetes(return_X_y=True); return X,y,'reg'
    if name=='breast_cancer': X,y = load_breast_cancer(return_X_y=True); return X,y.astype(float),'clf'

res = {}
for name in ['friedman1_1000','friedman1_5000','diabetes','breast_cancer']:
    for seed in range(5):
        X,y,task = data(name, seed)
        Xa,Xte,ya,yte = train_test_split(X,y,test_size=0.25,random_state=seed)
        Xtr,Xva,ytr,yva = train_test_split(Xa,ya,test_size=0.2,random_state=seed)
        for mdl in [5,20]:
            for honest in [False, True]:
                b,base,it = fit_lgb(Xtr,ytr,Xva,yva,task,honest,mdl)
                f = b.predict(Xte, raw_score=True, num_iteration=it)+base
                res.setdefault((name,f'LGB{"-honest" if honest else ""} mdl={mdl}'),[]).append(score(task,f,yte))
        for bt in ['Plain','Ordered']:
            M = CatBoostRegressor if task=='reg' else CatBoostClassifier
            m = M(iterations=2000, learning_rate=0.05, boosting_type=bt, verbose=0, random_seed=seed,
                  od_type='Iter', od_wait=100, thread_count=4)
            m.fit(Xtr,ytr,eval_set=(Xva,yva), use_best_model=True)
            f = m.predict(Xte) if task=='reg' else m.predict(Xte, prediction_type='RawFormulaVal')
            res.setdefault((name,f'CatBoost-{bt}'),[]).append(score(task,f,yte))
    print(name, flush=True)
import collections
by = collections.defaultdict(dict)
for (d,m),v in res.items(): by[d][m]=v
for d,ms in by.items():
    print('\n==',d)
    for m,v in ms.items(): print(f'  {m:24s} {np.mean(v):.4f}  ({" ".join(f"{x:.3f}" for x in v)})')
    for mdl in [5,20]:
        a=np.array(ms[f'LGB mdl={mdl}']); b=np.array(ms[f'LGB-honest mdl={mdl}'])
        print(f'  honest/plain mdl={mdl}: mean ratio {np.mean(b/a):.4f}, wins {int((b<a).sum())}/5')
