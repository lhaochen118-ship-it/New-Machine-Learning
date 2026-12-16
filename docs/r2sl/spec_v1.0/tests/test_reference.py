import unittest
import numpy as np
from itertools import combinations
from reference.r2sl_reference import (split_indices,ridge,covariance_factor,energy,replicated_variance,
    scalar_gate,capped_loss,certify,midrank,fit_bank,R2SLRegressor,_pair_decode)

class ReferenceTests(unittest.TestCase):
    def test_split(self):
        s=split_indices(201,2); ids=np.concatenate(list(s.values()))
        self.assertEqual(len(set(ids)),201)
        self.assertEqual(len(s["A"]),25)
        np.testing.assert_array_equal(ids,np.concatenate(list(split_indices(201,2).values())))
    def test_ridge_energy(self):
        rng=np.random.default_rng(1); P=rng.normal(size=(200,8)); r=rng.normal(size=200)
        S=P.T@P/200; m=P.T@r/200; w=ridge(P,r)
        np.testing.assert_allclose(w,np.linalg.solve(S+.1*np.eye(8),m),atol=1e-11)
        self.assertAlmostEqual(energy(m,m,covariance_factor(P)),float(w@m))
        self.assertAlmostEqual(2*w@m-w@S@w,w@m+.1*w@w)
    def test_variance(self):
        m=np.array([0.,0.]); W=np.eye(2); CA=np.diag([2.,3.]); CB=np.diag([4.,5.])
        self.assertEqual(replicated_variance(m,W,CA,CB),23.)
    def test_gate(self):
        self.assertEqual(scalar_gate(-.1,2),0); self.assertEqual(scalar_gate(.4,.8),.5)
        self.assertEqual(scalar_gate(2.,.8),1.); self.assertEqual(scalar_gate(1.,0),0.)
    def test_capped_and_certificate(self):
        self.assertEqual(capped_loss([1e308],[-1e308])[0],16.)
        n=4000; y=np.zeros(n); base=np.ones(n)*4
        k=("00",1.); sel,rows=certify(y,base,[(k,y)])
        self.assertEqual(sel,k); self.assertGreater(rows[0]["lcb"],0)
        self.assertIsNone(certify(y,y,[(k,base)])[0])
        self.assertIsNone(certify(y,y,[(k,y)])[0])
    def test_tie_and_order(self):
        n=4000; y=np.zeros(n); base=4+np.zeros(n)
        self.assertEqual(certify(y,base,[(("B",1.),y),(("A",1.),y)])[0],("A",1.))
    def test_rank_and_pair(self):
        x=np.array([[0],[1],[1],[3.]])
        np.testing.assert_allclose(midrank(x,np.sort(x,axis=0)).ravel(),[.125,.5,.5,.875])
        for d in range(2,20):
            self.assertEqual([_pair_decode(k,d) for k in range(d*(d-1)//2)],list(combinations(range(d),2)))
    def test_bank(self):
        X=np.random.default_rng(9).normal(size=(300,10)); sx,b=fit_bank(X,0)
        u=midrank(X,sx); self.assertEqual(len(b),6)
        for g in b:
            p=g.transform(X,u)
            self.assertTrue(np.isfinite(p).all()); self.assertLessEqual(p.shape[1],128)
        np.testing.assert_array_equal(b[0].transform(X,u),np.ones((300,1)))
    def test_C_label_mutation(self):
        rng=np.random.default_rng(7); X=rng.normal(size=(500,5)); y=X[:,0]+X[:,1]**2+rng.normal(0,.1,500)
        m=R2SLRegressor(seed=4).fit(X,y)
        yp=y.copy(); yp[split_indices(500,4)["C"]]+=5
        m2=R2SLRegressor(seed=4).fit(X,yp)
        self.assertEqual(m.scores_,m2.scores_)
        self.assertEqual(m.candidate_hash_,m2.candidate_hash_)
    def test_fallback_predict(self):
        X=np.random.default_rng(2).normal(size=(300,4)); y=np.ones(300)
        m=R2SLRegressor().fit(X,y)
        self.assertEqual(m.gamma_,0.)
        np.testing.assert_array_equal(m.predict(X),m.mu_+m.sigma_*m.base_.predict(X))
    def test_end_to_end_modes(self):
        X=np.random.default_rng(3).normal(size=(1000,6)); y=X[:,0]+np.sin(4*X[:,1])+X[:,2]*X[:,3]
        for variant in ["full","single","no_select","random","fixed_rff","fixed_linear"]:
            m=R2SLRegressor(mode="explore",variant=variant).fit(X,y)
            self.assertEqual(m.predict(X[:9]).shape,(9,))
            self.assertTrue(np.isfinite(m.predict(X[:9])).all())

if __name__=="__main__": unittest.main()
