"""P10/P11: supervised drug-evidence pooling; aggregate-only outputs."""
import argparse,json,hashlib,copy,time
from pathlib import Path
import numpy as np,pandas as pd,torch
from scipy.stats import rankdata,spearmanr
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

def load(pool,p0,folds):
    l=pd.read_csv(p0/'benchmark_proteins.csv'); t=pd.read_csv(pool/'targets.csv'); i=pd.read_csv(pool/'indications.csv'); plan=json.loads(folds.read_text()); l['shared']=l.gene.map(plan['folds']); assert l.shared.notna().all() and set(l.gene)==set(plan['folds'])
    for d,g in l.groupby('disease'):
        q=plan['per_disease'][d]; assert q['n']==len(g) and q['n_pos']==g.label.sum(); assert q['fold_sizes']==g.shared.value_counts().reindex(range(6),fill_value=0).tolist(); assert q['fold_positives']==g[g.label==1].shared.value_counts().reindex(range(6),fill_value=0).tolist()
    assert not l.duplicated(['gene','disease']).any() and l.label.isin([0,1]).all(); l=l[l.degree>0].reset_index(drop=True); diseases=sorted(l.disease.unique()); l['didx']=l.disease.map({d:j for j,d in enumerate(diseases)})
    genes=t.groupby('gene_symbol').drug_node.apply(lambda x:sorted(set(x))).to_dict(); deg=t.groupby('drug_node').gene_symbol.nunique().to_dict(); pop=i.groupby('drug_node').disease_node.nunique().to_dict(); known=i.groupby('disease_node').drug_node.apply(set).to_dict()
    files=[pool/f'scores_{a}_{s}.csv.gz' for a in ['A','C'] for s in range(1,6)]; keys=['disease_id','mondo','disease_node','drug_node','drug_id']; ref=None; ranked=[]
    for f in files:
        df=pd.read_csv(f,dtype={'mondo':str}); assert len(df)==119355 and df.groupby('disease_id').size().eq(7957).all() and np.isfinite(df.score).all() and not df.duplicated(['disease_id','drug_node']).any()
        if ref is None: ref=df[keys].copy()
        else: assert ref.equals(df[keys])
        ranked.append(df.groupby('disease_id').score.transform(lambda x:rankdata(x,method='average')/len(x)).to_numpy())
    ref['A']=np.mean(ranked[:5],axis=0);ref['C']=np.mean(ranked[5:],axis=0); bag=[None]*len(l); clean=np.zeros(len(l),bool); fixed=np.zeros((len(l),8))
    for d,g in l.groupby('disease',sort=False):
        dd=ref[ref.disease_id==d]; dn=int(dd.disease_node.iloc[0]);assert dd.disease_node.nunique()==1; drug=dd.drug_node.to_numpy(); ix={v:j for j,v in enumerate(drug)};k=known.get(dn,set()); ar=dd.A.to_numpy();cr=dd.C.to_numpy(); mat=np.stack([np.log1p([deg.get(a,0) for a in drug]),np.log1p([pop.get(a,0)-int(a in k) for a in drug]),ar,cr],axis=1).astype(np.float32); cdfs=[rankdata(v,method='max')/len(v) for v in [ar,cr]]
        for j,row in g.iterrows():
            drugs=genes[row.gene]; ids=np.array([ix[a] for a in drugs]);assert len(ids)==row.degree;bag[j]=mat[ids];clean[j]=not bool(set(drugs)&k)
            for z,(v,cdf) in enumerate(zip([ar,cr],cdfs)):
                x=v[ids];fixed[j,4*z:4*z+4]=[x.max(),x.mean(),np.sort(x)[-3:].mean(),cdf[ids].max()**len(ids)]
    l['clean']=clean; lengths=np.array([len(b) for b in bag]); assert np.array_equal(lengths,l.degree); offsets=np.r_[0,np.cumsum(lengths)]; flat=np.concatenate(bag);summary=np.stack([np.r_[np.log1p(len(b)),b[:,:2].mean(0),b[:,:2].max(0)] for b in bag]); audit={'n_rows':len(l),'n_positive':int(l.label.sum()),'n_genes':int(l.gene.nunique()),'n_diseases':len(diseases),'n_instances':len(flat),'max_bag':int(lengths.max()),'fold_counts':l.groupby('shared').agg(n=('label','size'),positive=('label','sum'),clean=('clean','sum')).to_dict('index'),'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files+[pool/'targets.csv',pool/'indications.csv',p0/'benchmark_proteins.csv',folds]}};return l,flat,offsets,lengths,summary,fixed,audit
class Data:
    def __init__(self,l,flat,offsets,lengths,summary,fixed):
        self.l=l;self.flat=flat;self.offsets=offsets;self.lengths=lengths;self.summary=summary;self.fixed=fixed;self.y=l.label.to_numpy();self.d=l.didx.to_numpy();self.f=l.shared.to_numpy();self.clean=l.clean.to_numpy();self.degree=l.degree.to_numpy();self.names=dict(zip(l.didx,l.disease))
    def batch(self,idx,cols,use_deg):
        n=self.lengths[idx];seg=np.repeat(np.arange(len(idx)),n);ii=np.repeat(self.offsets[idx],n)+np.arange(n.sum())-np.repeat(np.r_[0,np.cumsum(n)[:-1]],n);x=self.flat[ii][:,cols].copy()
        for j,c in enumerate(cols):x[:,j]=x[:,j]/3 if c<2 else (x[:,j]-.5)*2
        return torch.from_numpy(x),torch.from_numpy(seg),torch.from_numpy(n.astype(np.float32)),torch.from_numpy(np.log1p(n[:,None]).astype(np.float32)/3)
    def macro(self,idx,s,mask=None,rho=True):
        if mask is not None:idx=idx[mask];s=s[mask]
        out=[]
        for d in np.unique(self.d[idx]):
            m=self.d[idx]==d;y=self.y[idx[m]];v=s[m]
            if len(np.unique(y))<2:continue
            out.append((d,len(y),int(y.sum()),average_precision_score(y,v),roc_auc_score(y,v),float(spearmanr(v,self.degree[idx[m]]).statistic) if rho and np.ptp(v)>0 and np.ptp(self.degree[idx[m]])>0 else np.nan))
        return out
    def ap(self,idx,s):return np.mean([r[3] for r in self.macro(idx,s,rho=False)])
class SetNet(nn.Module):
    def __init__(self,n,att,use_deg,h=16):
        super().__init__();self.enc=nn.Sequential(nn.Linear(n,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU());self.att=att;self.use_deg=use_deg
        if att:self.v=nn.Linear(h,h);self.u=nn.Linear(h,h);self.w=nn.Linear(h,1,bias=False)
        self.head=nn.Sequential(nn.Linear(h+int(use_deg),h),nn.ReLU(),nn.Linear(h,1))
    def forward(self,x,seg,n,ld):
        z=self.enc(x);b=len(n)
        if self.att:
            a=self.w(torch.tanh(self.v(z))*torch.sigmoid(self.u(z))).flatten();a=torch.exp(a.clamp(-15,15));den=torch.zeros(b).index_add_(0,seg,a);w=a/den[seg]
        else:w=1/n[seg]
        agg=torch.zeros((b,z.shape[1])).index_add_(0,seg,z*w[:,None]);return self.head(torch.cat([agg,ld],1) if self.use_deg else agg).flatten()
LOGS={'log_degree':[0],'log_topology':list(range(5)),'log_A':list(range(5,9)),'log_C':list(range(9,13)),'log_topo_A':list(range(9)),'log_topo_C':list(range(5))+list(range(9,13)),'log_topo_AC':list(range(13))}
NETS={'deep_C':([3],False,False),'deep_topo_C':([0,1,3],False,True),'att_C':([3],True,False),'att_topology':([0,1],True,True),'att_topo_A':([0,1,2],True,True),'att_topo_C':([0,1,3],True,True),'att_topo_AC':([0,1,2,3],True,True)}
def fit_log(data,name,tr,va,te):
    X=np.c_[data.summary,data.fixed][:,LOGS[name]];sc=StandardScaler().fit(X[tr]);x=sc.transform(X);best=None
    for c in [.01,.1,1.]:
        model=LogisticRegression(C=c,max_iter=400,solver='lbfgs').fit(x[tr],data.y[tr]);v=data.ap(va,model.decision_function(x[va]));
        if best is None or v>best[0]:best=(v,c,model)
    return best[2].decision_function(x[te]),{'val_ap':float(best[0]),'C':best[1]}
def fit_net(data,name,tr,va,te,seed,epochs):
    cols,att,use_deg=NETS[name];torch.manual_seed(seed);rng=np.random.default_rng(seed);model=SetNet(len(cols),att,use_deg);opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001);pos=float(data.y[tr].sum());pw=torch.tensor((len(tr)-pos)/pos,dtype=torch.float32);lossfn=nn.BCEWithLogitsLoss(pos_weight=pw);best=None
    def predict(idx):
        model.eval();out=[]
        with torch.no_grad():
            for chunk in np.array_split(idx,max(1,int(np.ceil(len(idx)/1024)))):out.append(model(*data.batch(chunk,cols,use_deg)).numpy())
        return np.concatenate(out)
    for ep in range(1,epochs+1):
        model.train();order=rng.permutation(tr)
        for chunk in np.array_split(order,max(1,int(np.ceil(len(order)/1024)))):
            opt.zero_grad();p=model(*data.batch(chunk,cols,use_deg));loss=lossfn(p,torch.from_numpy(data.y[chunk].astype(np.float32)));loss.backward();opt.step()
        if ep%2==0 or ep==epochs:
            v=data.ap(va,predict(va))
            if best is None or v>best[0]:best=(v,ep,copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2]);return predict(te),{'val_ap':float(best[0]),'epoch':best[1],'seed':seed,'params':sum(p.numel() for p in model.parameters()),'pos_weight':float(pw)}
def main():
    p=argparse.ArgumentParser();p.add_argument('--pool',type=Path,required=True);p.add_argument('--p0',type=Path,required=True);p.add_argument('--folds',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=12);p.add_argument('--mode',choices=['seen','lodo','restricted_train'],default='seen');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1);torch.set_num_interop_threads(1);l,flat,offsets,lengths,summary,fixed,audit=load(a.pool,a.p0,a.folds);data=Data(l,flat,offsets,lengths,summary,fixed);(a.out/'audit.json').write_text(json.dumps(audit,indent=2));print('AUDIT',{k:v for k,v in audit.items() if k!='sha256'},flush=True);rows=[];configs=[];start=time.time()
    def add(name,idx,pred,fold,heldout):
        for scope,mask in [('covered',np.ones(len(idx),bool)),('restricted',data.clean[idx])]:
            for d,n,pos,ap,auc,rho in data.macro(idx,pred,mask):rows.append(dict(model=name,validation_fold=fold,heldout=heldout,scope=scope,disease=data.names[d],n=n,n_pos=pos,ap=ap,auc=auc,degree_rho=rho))
    def save():
        pd.DataFrame(rows).to_csv(a.out/f'{a.mode}_per_disease.csv',index=False);pd.DataFrame(configs).to_csv(a.out/f'{a.mode}_configs.csv',index=False)
    cases=[(v,-1) for v in range(1,6)] if a.mode!='lodo' else [(1,d) for d in sorted(data.names)]
    for v,h in cases:
        elig=(data.d!=h) if h>=0 else np.ones(len(l),bool);elig=elig & data.clean if a.mode=='restricted_train' else elig;tr=np.flatnonzero((data.f!=0)&(data.f!=v)&elig);va=np.flatnonzero((data.f==v)&elig);te=np.flatnonzero((data.f==0)&((data.d==h) if h>=0 else True));assert not set(l.gene.iloc[tr])&set(l.gene.iloc[te]) and not set(l.gene.iloc[va])&set(l.gene.iloc[te]) and not set(l.gene.iloc[tr])&set(l.gene.iloc[va]);assert len(np.unique(data.y[tr]))==2
        if h>=0:assert h not in data.d[tr] and h not in data.d[va]
        held=data.names[h] if h>=0 else 'none'
        for name,pred in [('degree',data.degree[te]),('constant',np.ones(len(te)))]+[(f'{arm}_{m}',data.fixed[te,4*i+j]) for i,arm in enumerate(['A','C']) for j,m in enumerate(['max','mean','top3','adjusted'])]:add(name,te,pred,v,held)
        logs=list(LOGS) if a.mode=='seen' else ['log_topology','log_topo_A','log_topo_C','log_topo_AC'];nets=list(NETS) if a.mode=='seen' else ['att_topology','att_topo_A','att_topo_C']
        if a.mode=='restricted_train':nets=nets+['att_topo_AC']
        for name in logs+nets:
            pred,cfg=fit_log(data,name,tr,va,te) if name in LOGS else fit_net(data,name,tr,va,te,100+v,a.epochs);add(name,te,pred,v,held);configs.append(dict(model=name,validation_fold=v,heldout=held,n_train=len(tr),n_val=len(va),n_test=len(te),**cfg));print(a.mode,v,held,name,'val',round(cfg['val_ap'],4),'test',round(data.ap(te,pred),4),'sec',round(time.time()-start),flush=True)
        save()
    df=pd.DataFrame(rows);macro=df.groupby(['model','scope','validation_fold','heldout'])[['ap','auc','degree_rho']].mean().reset_index();macro.to_csv(a.out/f'{a.mode}_macro.csv',index=False);summ=macro.groupby(['model','scope'])[['ap','auc','degree_rho']].agg(['mean','std']);summ.to_csv(a.out/f'{a.mode}_summary.csv');print(summ.to_string(),flush=True)
if __name__=='__main__':main()
