"""Round 9 confirmatory tests (docs/graft_experiment_plan.md, Amendments 1-2).

    python experiments/round9_confirm.py benchmark/results/round9/confirm21_graft.jsonl GRAFT
    python experiments/round9_confirm.py benchmark/results/round9/confirm21_oqb_and_uniform.jsonl OQB
"""
import json, collections, os, sys
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from experiments.round9_stats import holm, boot_ci, rank_biserial
from scipy.stats import wilcoxon
B=collections.defaultdict(dict)
for l in open(os.path.join(os.path.dirname(__file__), '..', 'benchmark', 'ega_study/results/extended.jsonl')):
    r=json.loads(l)
    if r['status']=='ok': B[r['algorithm']][(r['dataset'],r['seed'])]=1-r['test_'+r['main_metric']]
for l in open(sys.argv[1]):
    r=json.loads(l)
    if r['status']=='ok': B[r['algorithm']][(r['dataset'],r['seed'])]=1-r['test_'+r['main_metric']]
cand=sys.argv[2] if len(sys.argv)>2 else 'OQB'
ds=sorted({k[0] for k in B['CatBoost']})
keep=[d for d in ds if all(sum(1 for s in range(5) if (d,s) in B[a])==5 for a in [cand,'CatBoost','LightGBM','XGBoost'])]
print('datasets used', len(keep), 'dropped', sorted(set(ds)-set(keep)))
rows=[]
for b in ['CatBoost','LightGBM','XGBoost'] + (['OQB_UNIFORM'] if cand=='OQB' and len(B['OQB_UNIFORM'])>=5*len(keep) else []):
    rel=np.array([np.mean([(B[cand][(d,s)]-B[b][(d,s)])/B[b][(d,s)] for s in range(5)]) for d in keep])
    dif=np.array([np.mean([B[cand][(d,s)]-B[b][(d,s)] for s in range(5)]) for d in keep])
    nz=dif[dif!=0]
    pl=wilcoxon(nz,alternative='less').pvalue; p2=wilcoxon(nz).pvalue
    rows.append((b,(dif<0).sum(),(dif==0).sum(),(dif>0).sum(),rel.mean(),np.median(rel),boot_ci(rel),pl,p2,rank_biserial(dif)))
h=holm([r[7] for r in rows[:3]]); hw=holm([r[8] if r[4]>0 else 1 for r in rows[:3]])
for i,r in enumerate(rows):
    print(f"{r[0]:12s} W/T/L {r[1]}/{r[2]}/{r[3]}  mean {r[4]*100:+.2f}% median {r[5]*100:+.2f}% CI [{r[6][0]*100:+.2f},{r[6][1]*100:+.2f}]  p<{r[7]:.4f}" + (f" Holm {h[i]:.4f} p2 {r[8]:.4f} Holm-worse {hw[i]:.4f}" if i<3 else f" p2 {r[8]:.4f}") + f" r_rb {r[9]:+.2f}")
cb=rows[0]
print('C1', 'PASS' if cb[7]<0.05 and cb[4]<0 else 'FAIL')
print('C2', 'PASS' if all(x<0.05 for x in h) else 'FAIL')
print('C3', 'PASS' if all(x>=0.05 for x in hw) else 'FAIL')
# robustness: drop the largest-effect dataset
relcb=np.array([np.mean([(B[cand][(d,s)]-B['CatBoost'][(d,s)])/B['CatBoost'][(d,s)] for s in range(5)]) for d in keep])
dcb=np.array([np.mean([B[cand][(d,s)]-B['CatBoost'][(d,s)] for s in range(5)]) for d in keep])
j=int(np.argmax(np.abs(relcb))); m=np.arange(len(keep))!=j; nz=dcb[m][dcb[m]!=0]
print(f"robustness (descriptive, not a gate): without {keep[j]} vs CatBoost W/T/L {(dcb[m]<0).sum()}/{(dcb[m]==0).sum()}/{(dcb[m]>0).sum()} mean {relcb[m].mean()*100:+.2f}% p<{wilcoxon(nz,alternative='less').pvalue:.4f}")
