"""Exploratory paired contrasts; no independence assumed for Monte Carlo draws as trained seeds."""
import argparse,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t

def holm(p):
    p=np.asarray(p); ix=np.argsort(p); adj=np.empty(len(p)); adj[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p))))); return adj

def main():
    a=argparse.ArgumentParser(); a.add_argument('--out',type=Path,required=True); a=a.parse_args(); rows=[]; rng=np.random.default_rng(424242); signs=np.array(list(itertools.product([-1,1],repeat=5)))
    for f in sorted(a.out.glob('*_summary.csv')):
        if f.name.startswith('paired'): continue
        s=pd.read_csv(f); sel=(s.scope=='fold0')&(s.metric=='ap')&s.arm.isin(['A','C']); s['p_holm_fold0_AP_8']=np.nan; s.loc[sel,'p_holm_fold0_AP_8']=holm(s.loc[sel,'p_upper']); s.to_csv(f,index=False)
    z=np.load(a.out/'global_null.npz'); o=z['observed']; n=z['null']; delta=o[:,5:]-o[:,:5]; ds=delta.mean(0); dd=delta.mean(1); boots=rng.integers(0,len(dd),size=(10000,len(dd)))
    for k,m in enumerate(z['methods']):
        for q,scope in enumerate(z['scopes']):
            for r,metric in enumerate(z['metrics']):
                v=ds[:,k,q,r]; d=dd[:,k,q,r]; est=v.mean(); hw=t.ppf(.975,4)*v.std(ddof=1)/np.sqrt(5); sign_null=(signs*v).mean(1); boot=d[boots].mean(1); rows.append(dict(pooling=m,scope=scope,metric=metric,delta=est,positive_seeds=int((v>0).sum()),seed_t_ci_low=est-hw,seed_t_ci_high=est+hw,seed_signflip_p_two_sided=np.mean(np.abs(sign_null)>=abs(est)-1e-14),positive_diseases=int((d>0).sum()),disease_bootstrap_low=np.quantile(boot,.025),disease_bootstrap_high=np.quantile(boot,.975)))
    pd.DataFrame(rows).to_csv(a.out/'paired_contrasts.csv',index=False)
if __name__=='__main__':main()
