"""Paired graph-preserving drug-score permutations; same graph and populations as P7."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from numba import njit
import numba
METHODS=['max','mean','top3','adjusted_max']; SCOPES=['all','clean','fold0','fold0_clean']; METRICS=['ap','auc']
@njit
def pool(s,r,off,ix):
    out=np.empty((4,len(off)-1))
    for i in range(len(off)-1):
        a,b,c=-np.inf,-np.inf,-np.inf; total=0.; mx=0.; k=off[i+1]-off[i]
        for j in range(off[i],off[i+1]):
            z=s[ix[j]]; total+=z; mx=max(mx,r[ix[j]])
            if z>a: c=b; b=a; a=z
            elif z>b: c=b; b=z
            elif z>c: c=z
        out[0,i]=a; out[1,i]=total/k
        out[2,i]=a if k==1 else ((a+b)/2 if k==2 else (c+b+a)/3)
        out[3,i]=mx**k
    return out
@njit
def evaluate(s,y,masks,counts):
    order=np.argsort(s)[::-1]; ret=np.zeros((4,2)); tp=np.zeros(4); fp=np.zeros(4); pos=np.zeros(4); neg=np.zeros(4)
    a=0
    while a<len(order):
        b=a+1
        while b<len(order) and s[order[b]]==s[order[a]]: b+=1
        pos[:]=0; neg[:]=0
        for j in range(a,b):
            i=order[j]
            for q in range(4):
                if masks[q,i]:
                    if y[i]==1: pos[q]+=1
                    else: neg[q]+=1
        for q in range(4):
            tp[q]+=pos[q]; fp[q]+=neg[q]
            if tp[q]+fp[q]>0: ret[q,0]+=pos[q]*tp[q]/(tp[q]+fp[q])
            ret[q,1]+=neg[q]*(tp[q]-0.5*pos[q])
        a=b
    for q in range(4):
        ret[q,0]/=counts[q,0]; ret[q,1]/=counts[q,0]*counts[q,1]
    return ret
@njit
def run(scores,ranks,perms,off,ix,y,masks,counts):
    out=np.empty((len(perms),len(scores),4,4,2))
    for b in range(len(perms)):
        for j in range(len(scores)):
            p=perms[b]; z=pool(scores[j,p],ranks[j,p],off,ix)
            for k in range(4): out[b,j,k]=evaluate(z[k],y,masks,counts)
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--pool',type=Path,required=True); p.add_argument('--p0',type=Path,required=True); p.add_argument('--p7',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--reps',type=int,default=500); p.add_argument('--seed',type=int,default=20261213); p.add_argument('--mode',choices=['global','degree_stratified'],default='global'); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    audit=json.loads((a.p7/'audit.json').read_text()); sources={f.name:f for f in list(a.pool.glob('scores_*.csv.gz'))+[a.pool/'targets.csv',a.pool/'indications.csv',a.p0/'benchmark_proteins.csv']}; assert set(sources)==set(audit['sha256']); assert all(hashlib.sha256(f.read_bytes()).hexdigest()==audit['sha256'][n] for n,f in sources.items())
    labs=pd.read_csv(a.p0/'benchmark_proteins.csv'); targets=pd.read_csv(a.pool/'targets.csv'); inds=pd.read_csv(a.pool/'indications.csv'); by_gene=targets.groupby('gene_symbol').drug_node.apply(lambda x:sorted(set(x))).to_dict(); known=inds.groupby('disease_node').drug_node.apply(set).to_dict(); drug_deg=targets.groupby('drug_node').gene_symbol.nunique().to_dict(); files=sorted(a.pool.glob('scores_*.csv.gz')); dfs=[pd.read_csv(f,dtype={'mondo':str}) for f in files]; keys=['disease_id','mondo','disease_node','drug_node','drug_id']; assert all(dfs[0][keys].equals(d[keys]) for d in dfs); assert len(dfs)==10; diseases=list(labs.disease.unique()); assert len(diseases)==15
    ref=pd.read_csv(a.p7/'observed_per_disease.csv'); errors=[]; allnull=[]; obs=[]; rng=np.random.default_rng(a.seed); start=time.monotonic()
    for did in diseases:
        dd=dfs[0][dfs[0].disease_id==did]; drugs=dd.drug_node.to_numpy(); dn=int(dd.disease_node.iloc[0]); di={v:i for i,v in enumerate(drugs)}; S=np.stack([d.loc[d.disease_id==did,'score'].to_numpy() for d in dfs]); R=np.stack([rankdata(s,method='max')/len(s) for s in S]); lab=labs[(labs.disease==did)&(labs.degree>0)]; arr=[np.array([di[v] for v in by_gene[g]],dtype=np.int64) for g in lab.gene]; deg=np.array([len(v) for v in arr]); assert np.array_equal(deg,lab.degree.to_numpy()); y=lab.label.to_numpy(dtype=np.int64); clean=np.array([not(set(drugs[ii])&known.get(dn,set())) for ii in arr]); fold=lab.fold.to_numpy()==0; masks=np.stack([np.ones(len(y),bool),clean,fold,clean&fold]); counts=np.stack([masks@y,masks@(1-y)],axis=1); assert (counts>0).all(); off=np.r_[0,np.cumsum(deg)]; ix=np.concatenate(arr); n=len(drugs)
        observed=run(S,R,np.arange(n,dtype=np.int64)[None,:],off,ix,y,masks,counts)[0]
        for j in range(10):
            for k,m in enumerate(METHODS):
                for q,scope in enumerate(SCOPES):
                    rr=ref[(ref.arm==('A' if j<5 else 'C'))&(ref.seed==j%5+1)&(ref.disease==did)&(ref.pooling==m)&(ref.scope==scope)].iloc[0]; errors.append(dict(disease=did,model=j,pooling=m,scope=scope,ap_diff=observed[j,k,q,0]-rr.ap,auc_diff=observed[j,k,q,1]-rr.auc)); assert np.allclose(observed[j,k,q],[rr.ap,rr.auc],rtol=0,atol=0.001),(did,j,m,scope,observed[j,k,q],rr.ap,rr.auc)
        perms=np.empty((a.reps,n),dtype=np.int64); degrees=np.array([drug_deg.get(d,0) for d in drugs]); bins=np.searchsorted([1,2,4,8,16,32],degrees,side='right'); groups=[np.flatnonzero(bins==k) for k in np.unique(bins)]
        for b in range(a.reps):
            if a.mode=='global': perms[b]=rng.permutation(n)
            else:
                for g in groups: perms[b,g]=rng.permutation(g)
        null=run(S,R,perms,off,ix,y,masks,counts); allnull.append(null); obs.append(observed); print(did,'done',round(time.monotonic()-start,1),'s',flush=True)
    pd.DataFrame(errors).to_csv(a.out/f'{a.mode}_observed_check.csv',index=False); null=np.stack(allnull); observed=np.stack(obs); np.savez_compressed(a.out/f'{a.mode}_null.npz',null=null,observed=observed,diseases=np.array(diseases),methods=METHODS,scopes=SCOPES,metrics=METRICS)
    nm=null.mean(axis=0); om=observed.mean(axis=0); rows=[]; per=[]
    def summary(o,v): return dict(observed=float(o),null_mean=float(v.mean()),null_sd=float(v.std(ddof=1)),null_q025=float(np.quantile(v,.025)),null_q975=float(np.quantile(v,.975)),excess=float(o-v.mean()),p_upper=float((1+(v>=o).sum())/(1+len(v))))
    for arm,sl in [('A',slice(0,5)),('C',slice(5,10)),('C-A',None)]:
        o=om[sl].mean(0) if sl else (om[5:]-om[:5]).mean(0); v=nm[:,sl].mean(1) if sl else (nm[:,5:]-nm[:,:5]).mean(1)
        for k,m in enumerate(METHODS):
            for q,scope in enumerate(SCOPES):
                for r,metric in enumerate(METRICS): rows.append(dict(mode=a.mode,arm=arm,pooling=m,scope=scope,metric=metric,**summary(o[k,q,r],v[:,k,q,r])))
        if sl:
            for i,did in enumerate(diseases):
                od=observed[i,sl].mean(0); vd=null[i,:,sl].mean(1)
                for k,m in enumerate(METHODS):
                    for q,scope in enumerate(SCOPES):
                        for r,metric in enumerate(METRICS): per.append(dict(mode=a.mode,arm=arm,disease=did,pooling=m,scope=scope,metric=metric,**summary(od[k,q,r],vd[:,k,q,r])))
    pd.DataFrame(rows).to_csv(a.out/f'{a.mode}_summary.csv',index=False); pd.DataFrame(per).to_csv(a.out/f'{a.mode}_per_disease.csv',index=False)
    (a.out/f'{a.mode}_audit.json').write_text(json.dumps(dict(mode=a.mode,reps=a.reps,seed=a.seed,sha256=audit['sha256'],observed_max_abs_diff=pd.DataFrame(errors)[['ap_diff','auc_diff']].abs().max().to_dict(),numpy=np.__version__,pandas=pd.__version__,numba=numba.__version__,elapsed=time.monotonic()-start),indent=2)); print(pd.DataFrame(rows).query("scope=='fold0' and metric=='ap'").to_string(index=False),flush=True)
if __name__=='__main__': main()
