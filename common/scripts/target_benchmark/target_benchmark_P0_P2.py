#!/usr/bin/env python3
"""P0–P2: read-only inventory, mapping and release-fold degree baselines.
No model scores, no fitting, no GPU computations. Only use trusted release NPZ.
"""
import argparse, csv, hashlib, json, os, re, sys, zipfile
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(2**20), b''): h.update(b)
    return h.hexdigest()


def norm(x):
    if isinstance(x, bytes): x = x.decode('utf-8')
    return str(x).strip().upper()


def ontology_number(x):
    return str(x).strip().lstrip('0') or '0'


def locate(roots):
    result = defaultdict(list)
    skipped = {'.git','envs','cache','mamba','tools','wheels','embeddings','checkpoints',
               'txgnn_runs','predictions','logs','node_modules','__pycache__','.cache','models'}
    for root in roots:
        root = Path(root)
        if not root.is_dir(): continue
        for d, dirs, names in os.walk(root, followlinks=False):
            depth = len(Path(d).relative_to(root).parts)
            dirs[:] = [x for x in dirs if x not in skipped and not x.startswith('.')]
            if depth >= 8: dirs[:] = []
            for n in names:
                if n in {'kg.csv','node.csv','nodes.tab','mondo_references.csv','therapeutic_target_summary.csv','pool_targets.py','score_pairs.py'} or n.lower() == 'protscape_release_final.zip':
                    p = Path(d)/n
                    if p.is_file() and p not in result[n.lower()]: result[n.lower()].append(p)
    return result


def valid_kg(p):
    try:
        with p.open(encoding='utf-8', newline='') as f:
            return {'relation','display_relation','x_index','y_index','x_type','y_type','x_name','y_name','x_id','y_id','x_source','y_source'} <= set(next(csv.reader(f)))
    except (OSError, StopIteration): return False


def load_graph(p):
    targets = defaultdict(set); ind = defaultdict(set); diseases = {}; drugs = {}; gene_ids = defaultdict(set)
    with p.open(encoding='utf-8', newline='') as f:
        reader = csv.reader(f); ix = {k:i for i,k in enumerate(next(reader))}
        for r in reader:
            rel = r[ix['relation']]
            if rel not in ('drug_protein','indication'): continue
            if rel == 'drug_protein' and r[ix['display_relation']].strip().lower() != 'target': continue
            def node(s):
                return tuple(r[ix[s+'_'+k]] for k in ('type','index','id','name','source'))
            a,b = node('x'),node('y')
            if a[0] != 'drug': a,b = b,a
            if a[0] != 'drug': raise ValueError('Invalid drug edge')
            di = int(a[1]); drug = (a[2], a[4])
            if di in drugs and drugs[di] != drug: raise ValueError('Conflicting drug index '+str(di))
            drugs[di] = drug
            if rel == 'drug_protein':
                if b[0] != 'gene/protein': raise ValueError('Invalid target type '+b[0])
                g = norm(b[3]); gene_ids[g].add((b[2],b[4])); targets[g].add(di)
            else:
                if b[0] != 'disease': raise ValueError('Invalid indication type')
                dn = int(b[1]); entry = (b[2],b[3],b[4])
                if dn in diseases and diseases[dn] != entry: raise ValueError('Conflicting disease index '+str(dn))
                diseases[dn] = entry; ind[dn].add(di)
    return targets, ind, diseases, drugs, gene_ids


def read_cohort(path):
    # Release uses object arrays for genes/class names; only load trusted release files.
    with np.load(path, allow_pickle=True) as z:
        genes = np.array([norm(g) for g in z['genes'].reshape(-1)])
        y = np.asarray(z['labels']).reshape(-1)
        if len(genes) != len(y) or len(set(genes)) != len(genes) or not np.isin(y,[0,1]).all():
            raise ValueError('Invalid genes/labels in '+str(path))
        folds = np.full(len(y), -1, dtype=int)
        for k in range(6):
            raw = np.asarray(z[f'fold_{k}'])
            if raw.dtype.kind not in 'iu' or raw.ndim != 1: raise ValueError('Expected integer fold indices')
            ids = raw.astype(int)
            if (ids<0).any() or (ids>=len(y)).any() or len(set(ids))!=len(ids) or (folds[ids]!=-1).any():
                raise ValueError('Invalid/disjointness violation in fold '+str(k))
            folds[ids] = k
        if (folds<0).any(): raise ValueError('Incomplete folds')
        return genes,y.astype(int),folds


def metric(deg,y):
    # Threshold-grouped AP (ties together), and tie-averaged AUROC.
    pos=int(y.sum()); neg=len(y)-pos
    if not pos or not neg: return None,None
    tp=fp=0; ap=auc=0.0
    for d in sorted(set(deg), reverse=True):
        yy=y[deg==d]; p=int(yy.sum()); n=len(yy)-p
        auc += p*(neg-fp-n+0.5*n)
        tp+=p; fp+=n; ap += (p/pos)*(tp/(tp+fp))
    return ap,auc/(pos*neg)


def extract_release(archive,out):
    base=out/'release_subset'; base.mkdir(exist_ok=True)
    token='/data/downstream_tasks/therapeutic_target_dataset/'
    with zipfile.ZipFile(archive) as z:
        names=[n for n in z.namelist() if token in '/'+n and (n.endswith('/therapeutic_target_summary.csv') or ('/splits/' in n and n.endswith('.npz')))]
        for n in names:
            rel=('/'+n).split(token,1)[1]; p=base/rel
            if len(Path(rel).parts)>2 or '..' in Path(rel).parts or z.getinfo(n).file_size>100*2**20: raise ValueError('Unexpected archive member '+n)
            p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(z.read(n))
    summary=base/'therapeutic_target_summary.csv'
    return summary if summary.is_file() else None


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True,type=Path); p.add_argument('--root',action='append',default=[]); p.add_argument('--kg',type=Path); p.add_argument('--summary',type=Path); p.add_argument('--reference',type=Path); p.add_argument('--extract-only',type=Path)
    a=p.parse_args(); out=a.out; out.mkdir(parents=True,exist_ok=True)
    if a.extract_only:
        summary=extract_release(a.extract_only,out)
        if not summary: raise SystemExit('Release summary not found in ZIP')
        print('Extracted release subset:',summary.parent); return 0
    found=locate(a.root)
    inventory=[{'name':k,'path':str(p),'bytes':p.stat().st_size} for k,ps in found.items() for p in ps]
    write_csv(out/'inventory.csv',inventory,['name','path','bytes'])
    kg=a.kg or next((p for p in found['kg.csv'] if valid_kg(p)),None)
    if not kg or not valid_kg(kg): raise SystemExit('BLOCKED: raw PrimeKG kg.csv not found; inspect inventory.csv')
    print('KG:',kg,flush=True)
    targets,ind,diseases,drugs,gene_ids=load_graph(kg)
    degree=Counter({g:len(ds) for g,ds in targets.items()})
    graph={'kg':str(kg),'kg_sha256':sha(kg),'target_gene_symbols':len(targets),'target_drug_nodes':len(set().union(*targets.values())) if targets else 0,'target_pairs_by_symbol':sum(degree.values()),'ambiguous_target_symbols':sum(len(v)>1 for v in gene_ids.values()),'indication_disease_nodes':len(ind),'indication_pairs':sum(map(len,ind.values()))}
    (out/'graph_summary.json').write_text(json.dumps(graph,indent=2)); print(json.dumps(graph,indent=2),flush=True)
    write_csv(out/'protein_degree.csv',[{'gene':g,'degree':n,'n_source_ids':len(gene_ids[g])} for g,n in sorted(degree.items())],['gene','degree','n_source_ids'])
    write_csv(out/'drug_target_mapping.csv',[{'gene':g,'drug_node':d,'drug_id':drugs[d][0],'drug_source':drugs[d][1]} for g in sorted(targets) for d in sorted(targets[g])],['gene','drug_node','drug_id','drug_source'])
    write_csv(out/'known_indications.csv',[{'disease_node':dn,'disease_id':diseases[dn][0],'drug_node':d,'drug_id':drugs[d][0]} for dn in sorted(ind) for d in sorted(ind[dn])],['disease_node','disease_id','drug_node','drug_id'])
    summary=a.summary or next((p for p in found['therapeutic_target_summary.csv'] if 'therapeutic_target_dataset_shared_folds' not in str(p) and (p.parent/'splits').is_dir()),None)
    if not summary:
        for archive in found['protscape_release_final.zip']:
            try: summary=extract_release(archive,out)
            except (OSError, zipfile.BadZipFile, ValueError) as e: print('Archive unavailable:',archive,e,flush=True)
            if summary: break
    if not summary:
        print('PARTIAL: graph outputs saved. Official release summary/splits missing. No labelled evaluation performed.',flush=True); return 2
    ref=a.reference or next(iter(found['mondo_references.csv']),None)
    mondo=defaultdict(set)
    if ref:
        with ref.open(newline='',encoding='utf-8') as f:
            for r in csv.DictReader(f):
                mondo[(norm(r['ontology']),ontology_number(r['ontology_id']))].add(ontology_number(r['mondo_id']))
    with summary.open(newline='',encoding='utf-8') as f: tasks=list(csv.DictReader(f))
    if len({r['disease_id'] for r in tasks})!=len(tasks): raise ValueError('Duplicate release diseases')
    print('Release:',summary,'diseases:',len(tasks),flush=True)
    if len(tasks)!=15: print('WARNING: expected 15 diseases; found',len(tasks),flush=True)
    rows=[]; proteins=[]; candidates=[]; missing=[]; provenance=[]
    for r in tasks:
        did=r['disease_id']; split=summary.parent/'splits'/f'therapeutic_target_{did.lower()}.npz'
        if not split.is_file(): missing.append(did); continue
        g,y,f=read_cohort(split)
        provenance.append({'disease':did,'split':str(split),'sha256':sha(split)})
        ont,num=did.split('_',1); num=ontology_number(num)
        mids={num} if ont.upper()=='MONDO' else mondo.get((ont.upper(),num),set())
        # These are candidates among indication-bearing raw nodes; never silently pick one.
        dn=[(i,v) for i,v in diseases.items() if mids.intersection(ontology_number(x) for x in v[0].split('_'))]
        for i,v in sorted(dn): candidates.append({'disease':did,'mondo_candidates':'|'.join(sorted(mids)),'disease_node':i,'kg_id':v[0],'name':v[1],'source':v[2],'n_indicated_drugs':len(ind[i])})
        deg=np.array([degree[x] for x in g]); amb=np.array([len(gene_ids[x])>1 for x in g]);
        for i in range(len(g)): proteins.append({'disease':did,'gene':g[i],'label':int(y[i]),'fold':int(f[i]),'degree':int(deg[i]),'ambiguous_symbol':int(amb[i])})
        for scope,mask in [('all',np.ones(len(y),bool)),('fold0',f==0)]:
            for population,m in [('all_labelled',mask),('covered',mask&(deg>0)),('covered_unambiguous',mask&(deg>0)&~amb)]:
                yy=y[m]; dd=deg[m]; n=len(yy); pos=int(yy.sum()); neg=n-pos
                pp=int((mask&(y==1)).sum()); nn=int((mask&(y==0)).sum())
                ap,auc=metric(dd,yy)
                rows.append(dict(disease=did,scope=scope,population=population,n=n,positive=pos,negative=neg,prevalence=pos/n if n else None,positive_retained=pos/pp if pp else None,negative_retained=neg/nn if nn else None,median_degree_positive=float(np.median(dd[yy==1])) if pos else None,median_degree_negative=float(np.median(dd[yy==0])) if neg else None,degree_ap=ap,degree_auroc=auc))
    fields=['disease','scope','population','n','positive','negative','prevalence','positive_retained','negative_retained','median_degree_positive','median_degree_negative','degree_ap','degree_auroc']
    write_csv(out/'coverage_degree.csv',rows,fields)
    write_csv(out/'benchmark_proteins.csv',proteins,['disease','gene','label','fold','degree','ambiguous_symbol'])
    write_csv(out/'disease_mapping_candidates.csv',candidates,['disease','mondo_candidates','disease_node','kg_id','name','source','n_indicated_drugs'])
    write_csv(out/'split_provenance.csv',provenance,['disease','split','sha256'])
    (out/'benchmark_status.json').write_text(json.dumps({'summary':str(summary),'summary_sha256':sha(summary),'reference':str(ref) if ref else None,'expected_diseases':15,'found_diseases':len(tasks),'evaluated_diseases':len(provenance),'missing_splits':missing,'mapping':'raw KG node indices; exact alignment to Ghali files pending; disease candidates limited to indication-bearing nodes','metric':'threshold-grouped average precision; tie-averaged AUROC; no tuning'},indent=2))
    print('\nFOLD 0 — covered proteins (degree-only baseline)',flush=True)
    for r in rows:
        if r['scope']=='fold0' and r['population']=='covered':
            print(r['disease'], 'n=',r['n'],'pos=',r['positive'],'coverage+/-=',r['positive_retained'],r['negative_retained'],'AP=',r['degree_ap'],'AUROC=',r['degree_auroc'],flush=True)
    print('Outputs:',out,flush=True)
    return 2 if missing or len(tasks)!=15 else 0

if __name__=='__main__': sys.exit(main())
