"""Validate completeness and make paired disease-level descriptive bootstrap contrasts."""
from pathlib import Path
import argparse,json
import pandas as pd,numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).parent);a=p.parse_args();r=a.root
modes={'seen':('results',24,5,70),'lodo':('lodo_results',17,1,105),'restricted_train':('restricted_results',18,5,40)}
contrasts=[('att_topo_AC','degree'),('att_topo_AC','att_topology'),('att_topo_AC','log_topo_AC'),('att_topo_C','att_topo_A'),('log_topo_C','log_topo_A'),('att_topo_C','deep_topo_C'),('log_topo_C','log_topology'),('att_topo_C','att_topology')];rows=[]; audit={};summ=[]
for mode,(folder,nm,nv,nfit) in modes.items():
    d=pd.read_csv(r/folder/f'{mode}_per_disease.csv');c=pd.read_csv(r/folder/f'{mode}_configs.csv'); assert len(c)==nfit and len(d)==nm*nv*15*2;assert not d.duplicated(['model','scope','disease','validation_fold','heldout']).any();assert d.groupby(['model','scope']).size().eq(15*nv).all();assert d[['ap','auc']].notna().all().all();assert d[['ap','auc']].ge(0).all().all() and d[['ap','auc']].le(1).all().all();
    for scope,g in d.groupby('scope'):
        assert g.groupby('disease').n.nunique().eq(1).all() and g.groupby('disease').n_pos.nunique().eq(1).all();x=g.groupby(['disease','model']).ap.mean().unstack(); assert len(x)==15
        for m,b in contrasts:
            if m not in x or b not in x:continue
            delta=(x[m]-x[b]).to_numpy(); rng=np.random.default_rng(433);lo,hi=np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1),[.025,.975]);rows.append(dict(mode=mode,scope=scope,model=m,baseline=b,delta_ap=delta.mean(),bootstrap_low=lo,bootstrap_high=hi,diseases_improved=int((delta>0).sum()),n_diseases=len(delta)))
    s=d.groupby(['model','scope'])[['ap','auc','degree_rho']].mean().reset_index();s.insert(0,'protocol',mode);summ.append(s);audit[mode]={'model_configurations':len(c),'metric_rows':len(d),'all_diseases':True,'complete_matched_populations':True}
pd.DataFrame(rows).to_csv(r/'paired_disease_bootstrap.csv',index=False);pd.concat(summ).to_csv(r/'all_protocols_summary.csv',index=False);(r/'completion_audit.json').write_text(json.dumps(audit,indent=2));print(audit)
