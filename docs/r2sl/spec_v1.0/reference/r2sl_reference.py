"""Normative numeric-regression mechanism reference; not production integration.
Candidate maps, screening, fitting and certification remain separated.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.linear_model import Ridge

LAM, CAP, DELTA = .1, 16., .05
GAMMAS = (.25, .5, .75, 1.)

def split_indices(n, seed):
    if n < 200:
        raise ValueError("n must be >=200")
    order = np.random.default_rng(seed+104729).permutation(n)
    p, q = int(.55*n), int(.125*n)
    return dict(B0=order[:p], A=order[p:p+q], B=order[p+q:p+2*q],
                C=order[p+2*q:])

def ridge(phi, r, lam=LAM):
    n, p = phi.shape
    if n == 0 or p == 0 or lam <= 0:
        raise ValueError("empty matrix or nonpositive lambda")
    return cho_solve(cho_factor(phi.T@phi/n+lam*np.eye(p)),
                     phi.T@r/n)

def covariance_factor(phi, lam=LAM):
    n,p=phi.shape
    return cho_factor(phi.T@phi/n+lam*np.eye(p))

def moments(phi,r):
    return phi.T@r/len(r)

def energy(a,b,factor):
    return float(a@cho_solve(factor,b))

def replicated_variance(m,W,CA,CB):
    return float(m@W@CA@W@m+m@W@CB@W@m+np.trace(W@CB@W@CA))

def scalar_gate(a_lower,b_upper):
    return 0. if b_upper<=0 else float(np.clip(a_lower/b_upper,0,1))

def capped_loss(y,pred,cap=CAP):
    # Clip difference before square; both inputs must be finite.
    with np.errstate(over='ignore'):
        return np.minimum(np.abs(np.asarray(y)-np.asarray(pred)),np.sqrt(cap))**2

def certify(y, base, candidates, cap=CAP, delta=DELTA, method="bernstein"):
    """candidates: ordered list ((group_id,gamma), frozen_pred). Never refit post-gate."""
    if not 0<delta<1 or cap<=0 or len(y)<30:
        raise ValueError("invalid certification configuration")
    y=np.asarray(y,float); base=np.asarray(base,float)
    if (y.ndim!=1 or base.shape!=y.shape or not np.isfinite(y).all()
            or not np.isfinite(base).all()):
        raise ValueError("invalid calibration arrays")
    if not candidates: return None, []
    if len({key for key,_ in candidates})!=len(candidates):
        raise ValueError("duplicate candidate keys")
    n,M=len(y),len(candidates)
    baseline=capped_loss(y,base,cap)
    rows=[]
    for key,pred in sorted(candidates,key=lambda z:z[0]):
        pred=np.asarray(pred,float)
        if pred.shape!=y.shape or not np.isfinite(pred).all():
            raise ValueError("invalid candidate")
        d=baseline-capped_loss(y,pred,cap)
        mean=float(d.mean()); var=float(d.var(ddof=1))
        if method=="bernstein":
            z=np.log(2*M/delta)
            rad=float(np.sqrt(2*var*z/n)+14*cap*z/(3*(n-1)))
        elif method=="hoeffding":
            rad=float(cap*np.sqrt(2*np.log(M/delta)/n))
        else: raise ValueError("unknown method")
        rows.append(dict(key=key,mean=mean,variance=var,radius=rad,lcb=mean-rad))
    best=max(rows,key=lambda row:row["lcb"])
    return (best["key"] if best["lcb"]>0 else None),rows

def midrank(x,sorted_train):
    out=np.empty_like(x,dtype=float)
    for j in range(x.shape[1]):
        s=sorted_train[:,j]
        out[:,j]=(np.searchsorted(s,x[:,j],"left")+np.searchsorted(s,x[:,j],"right"))/(2.*len(s))
    return out

def _sample_indices(total,k,rng):
    return np.arange(total) if total<=k else np.sort(rng.choice(total,k,replace=False))

def _pair_decode(k,d):
    # lexicographic index for (i,j), i<j; O(log d) and no O(d²) list
    lo,hi=0,d-1
    while lo+1<hi:
        mid=(lo+hi)//2
        if mid*(2*d-mid-1)//2<=k: lo=mid
        else: hi=mid
    return lo,lo+1+k-lo*(2*d-lo-1)//2

@dataclass
class Group:
    key:str
    mapping:object
    center:np.ndarray
    scale:np.ndarray
    mask:np.ndarray
    def transform(self,X,U):
        p=self.mapping(X,U)[:,self.mask]
        return np.clip((p-self.center)/self.scale,-5,5)

def fit_bank(X,seed):
    d=X.shape[1]; sorted_x=np.sort(X,axis=0); U=midrank(X,sorted_x)
    groups=[]
    for gid,name in enumerate(["intercept","rank_linear","hinge","pair","rff","raw_linear"]):
        rng=np.random.default_rng(seed+1009+gid)
        if gid==0:
            mapping=lambda x,u: np.ones((len(x),1))
        elif gid in (1,5):
            idx=_sample_indices(d,128,rng)
            if gid==1: mapping=lambda x,u,idx=idx:u[:,idx]
            else: mapping=lambda x,u,idx=idx:x[:,idx]
        elif gid==2:
            idx=_sample_indices(3*d,128,rng); col=idx//3; q=np.array([.25,.5,.75])[idx%3]
            mapping=lambda x,u,col=col,q=q:np.maximum(u[:,col]-q,0)
        elif gid==3:
            total=d*(d-1)//2
            if total==0: continue
            pairs=np.array([_pair_decode(int(k),d) for k in _sample_indices(total,128,rng)])
            mapping=lambda x,u,p=pairs:(u[:,p[:,0]]-.5)*(u[:,p[:,1]]-.5)
        else:
            omega=rng.normal(0,2/np.sqrt(d),(d,128)); phase=rng.uniform(0,2*np.pi,128)
            mapping=lambda x,u,o=omega,p=phase:np.sqrt(2/128)*np.cos(u@o+p)
        phi=mapping(X,U)
        center=phi.mean(0); scale=phi.std(0); mask=scale>=1e-8
        if gid==0:
            center=np.zeros(1); scale=np.ones(1); mask=np.ones(1,dtype=bool)
        if mask.any():
            groups.append(Group(f"{gid:02d}_{name}",mapping,center[mask],scale[mask],mask))
    return sorted_x,groups

class R2SLRegressor:
    def __init__(self,seed=0,backbone_factory=None,mode="strict",variant="full"):
        self.seed=seed; self.backbone_factory=backbone_factory
        self.mode=mode; self.variant=variant

    def fit(self,X,y):
        X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=float)
        if X.ndim!=2 or X.shape[1]==0 or y.shape!=(len(X),) or not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("invalid input")
        if self.mode not in ("strict","explore") or self.variant not in ("full","single","random","no_select","fixed_rff","fixed_linear"):
            raise ValueError("invalid mode or variant")
        ids=split_indices(len(X),self.seed); i,a,b,c=(ids[s] for s in ("B0","A","B","C"))
        self.split_hash_=hashlib.sha256(np.concatenate([i,a,b,c]).tobytes()).hexdigest()
        self.mu_=float(y[i].mean()); self.sigma_=max(float(y[i].std()),1e-12)
        t=(y-self.mu_)/self.sigma_
        self.base_=self.backbone_factory() if self.backbone_factory else Ridge(alpha=1.)
        self.base_.fit(X[i],t[i])
        self.sorted_,bank=fit_bank(X[i],self.seed)
        p=np.r_[a,b]
        up=midrank(X[p],self.sorted_); u0=midrank(X[i],self.sorted_)
        rp=t[p]-self.base_.predict(X[p]); scores={}; cols={}
        for g in bank:
            pp=g.transform(X[p],up)
            f=covariance_factor(g.transform(X[i],u0))
            ma=moments(pp[:len(a)],rp[:len(a)])
            mb=moments(pp[len(a):],rp[len(a):])
            if self.variant=="single":
                m=moments(pp,rp); score=energy(m,m,f)
            else: score=energy(ma,mb,f)
            scores[g.key]=score; cols[g.key]=(g,pp)
        ordered=sorted(scores,key=lambda k:(-scores[k],k))
        if self.variant=="no_select": chosen=sorted(scores)
        elif self.variant=="random":
            chosen=sorted(np.random.default_rng(self.seed+2027).choice(sorted(scores),min(3,len(scores)),replace=False).tolist())
        elif self.variant.startswith("fixed_"):
            target={"fixed_rff":"04_rff","fixed_linear":"01_rank_linear"}[self.variant]
            chosen=[target] if target in scores else []
        else: chosen=[k for k in ordered if scores[k]>0][:3]
        self.scores_=scores; self.selected_=None; self.gamma_=0.; self.group_=None; self.w_=None; self.certificate_=[]
        # Fit/freeze candidate parameters before reading C labels.
        frozen={}
        for k in chosen:
            g,pp=cols[k]; w=ridge(pp,rp)
            for gamma in GAMMAS: frozen[(k,gamma)]=(g,w.copy())
        h=hashlib.sha256()
        # B0/A/B data, seeds, frozen fit predictions and map parameters identify
        # the construction; production must additionally hash serialized model.
        h.update(repr((self.seed,self.variant,self.mode,LAM,GAMMAS)).encode())
        h.update(X[i].tobytes()); h.update(t[i].tobytes())
        h.update(X[p].tobytes()); h.update(rp.tobytes())
        h.update(self.base_.predict(X[i]).tobytes())
        for key,(g,w) in sorted(frozen.items()):
            h.update(repr(key).encode()); h.update(w.tobytes())
            h.update(g.center.tobytes()); h.update(g.scale.tobytes())
            h.update(g.transform(X[i],u0).tobytes())
        self.candidate_hash_=h.hexdigest()
        if not frozen: return self
        uc=midrank(X[c],self.sorted_); bpred=self.base_.predict(X[c])
        preds=[(key,bpred+key[1]*(g.transform(X[c],uc)@w)) for key,(g,w) in sorted(frozen.items())]
        if self.mode=="strict":
            sel,self.certificate_=certify(t[c],bpred,preds)
        else:
            rows=[dict(key=k,mean=float(np.mean((t[c]-bpred)**2-(t[c]-pc)**2))) for k,pc in preds]
            best=max(rows,key=lambda z:z["mean"]); sel=best["key"] if best["mean"]>0 else None
            self.certificate_=rows
        if sel is not None:
            self.selected_=sel; self.gamma_=sel[1]; self.group_,self.w_=frozen[sel]
        return self

    def predict(self,X):
        X=np.asarray(X,float)
        if X.ndim!=2 or X.shape[1]!=self.sorted_.shape[1] or not np.isfinite(X).all():
            raise ValueError("invalid prediction input")
        pred=self.base_.predict(X)
        if self.gamma_:
            pred=pred+self.gamma_*(self.group_.transform(X,midrank(X,self.sorted_))@self.w_)
        return self.mu_+self.sigma_*pred

    def extra_info(self):
        return dict(scores=self.scores_,selected=self.selected_,gamma=self.gamma_,mode=self.mode,
                    certificate=self.certificate_,split_hash=self.split_hash_,candidate_hash=self.candidate_hash_)
