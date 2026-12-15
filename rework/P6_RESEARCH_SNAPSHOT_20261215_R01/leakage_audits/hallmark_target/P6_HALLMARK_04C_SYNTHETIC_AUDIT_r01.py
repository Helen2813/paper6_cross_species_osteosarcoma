#!/usr/bin/env python3
"""Read-only synthetic audit of selected historical 04c definitions; no import of the historical module, no data or network, no survival evaluator."""
import ast, hashlib, json, sys, zipfile
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Any
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import StratifiedKFold
import scipy, sklearn

NAMES=('collapse_probes_to_genes','HumanHallmarkTransformer','GeneTransformer','CenteredRidgeCox','symmetric_matrix_power','coral_beta_to_target')
COMPARE=NAMES+('tune_centered_ridge','tune_gene_elastic_net','fit_coxnet_path','stratified_splits','safe_uno_c','tau_from_training')
BASE='scripts/04c_run_classical_premise_test'
MIN_HALLMARK_GENES=10
SD_EPS=1e-12

def sha(b):return hashlib.sha256(b).hexdigest()
def require(v,msg):
    if not v:raise AssertionError(msg)
def audit(path):
    checks=[]
    def check(name,fn):
        fn();checks.append({'test':name,'status':'PASS'})
    with zipfile.ZipFile(path) as z:
        require(z.testzip() is None,'CRC'); blobs={n:z.read(n) for n in z.namelist() if n.endswith('.py')}
    require(len(blobs)==4,'expected 4 sources')
    defs=[]
    for suffix in ('','_v2','_v3'):
        t=ast.parse(blobs[BASE+suffix+'.py']);defs.append({n.name:n for n in t.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))})
    check('identical_AST_12_functions_across_3_versions',lambda:require(all(ast.dump(d[k],include_attributes=False)==ast.dump(defs[0][k],include_attributes=False) for d in defs for k in COMPARE),'AST mismatch'))
    # Compile only selected definitions; top-level file creation, main and I/O never executed.
    ns=dict(globals()); exec(compile(ast.Module(body=[defs[-1][k] for k in NAMES],type_ignores=[]),'<04c-selected-definitions>','exec'),ns)
    H=ns['HumanHallmarkTransformer']; G=ns['GeneTransformer']; C=ns['CenteredRidgeCox']; collapse=ns['collapse_probes_to_genes']; coral=ns['coral_beta_to_target']
    rng=np.random.default_rng(720413); X=rng.normal(size=(80,120)); X[:64,119]=3.0
    tr=X[:64].copy(); te=X[64:].copy(); alt=te.copy();alt[1:]=rng.normal(1000,100,size=alt[1:].shape)
    modules={f'H{i:02}':np.sort(rng.choice(119,20,replace=False)) for i in range(50)};modules['H00']=np.r_[np.arange(19),119];order=sorted(modules)
    h=H(modules,order).fit(tr)
    def close(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    check('train_gene_statistics',lambda:(close(h.gene_mean_,tr.mean(0)),close(h.gene_sd_,tr.std(0))))
    check('test_only_variable_gene_excluded',lambda:require(119 not in h.module_indices_['H00'],'test-only variance included'))
    def independent_reference():
        z=np.zeros_like(tr);v=tr.std(0)>SD_EPS;z[:,v]=(tr[:,v]-tr.mean(0)[v])/tr.std(0)[v];raw=np.column_stack([z[:,modules[m][v[modules[m]]]].mean(1) for m in order]);s=raw.std(0);s[s<=SD_EPS]=1;close(h.transform(tr),(raw-raw.mean(0))/s)
    check('independent_reference_train_scores',independent_reference)
    check('heldout_covariate_mutation_50_scores',lambda:close(h.transform(te)[0],h.transform(alt)[0]))
    check('single_sample_vs_batch',lambda:close(h.transform(te)[0],h.transform(te[:1])[0]))
    check('test_row_permutation',lambda:close(h.transform(te[::-1])[::-1],h.transform(te)))
    def insufficient():
        try:H({'H':np.r_[np.arange(9),119]},['H']).fit(tr)
        except RuntimeError as e:require('only 9 nonzero-variance' in str(e),'wrong error');return
        raise AssertionError('insufficient coverage accepted')
    check('training_coverage_9_rejected_even_if_test_variable',insufficient)
    check('training_coverage_10_accepted',lambda:require(H({'H':np.arange(10)},['H']).fit(tr).transform(te).shape==(16,1),'10 not accepted'))
    # A zero-variance module can occur even with variable genes.
    Xc=np.column_stack([tr[:,0]]*5+[-tr[:,0]]*5);hc=H({'H':np.arange(10)},['H']).fit(Xc)
    check('constant_pathway_sd_fallback',lambda:require(hc.module_sd_[0]==1.0 and np.isfinite(hc.transform(Xc)).all(),'constant module'))
    g=G().fit(tr)
    check('gene_transformer_training_only',lambda:(require(not g.valid_[119],'constant gene kept'),close(g.transform(te)[0],g.transform(alt)[0])))
    def inner_fold():
        # Fixed fold; a gene varies in the outer-training validation set only.
        x=tr.copy();x[:48,119]=0;x[48:,119]=np.arange(16);q=H(modules,order).fit(x[:48]);require(119 not in q.module_indices_['H00'],'inner-val information used');b=x[48:].copy();b[1:]+=12345;close(q.transform(x[48:])[0],q.transform(b)[0])
    check('inner_fold_transform_isolation',inner_fold)
    def collapse_test():
        p=pd.DataFrame([[1.,2.,3.],[7.,8.,9.],[3.,4.,5.]],index=['p1','p2','p3'],columns=['s1','s2','s3']);pm=pd.DataFrame({'probe_id':['p1','p2','p3'],'human_gene_symbol':['a','a','b'],'symbol_resolution_status':['UNIQUE_SYMBOL']*3});gu=pd.DataFrame({'human_gene_symbol':['a','b']});a,_=collapse(p,pm,gu,['s1','s2','s3']);p.loc[:,['s2','s3']]=999;b,_=collapse(p,pm,gu,['s1','s2','s3']);close(a[0],[4,3]);close(a[0],b[0]);
    check('probe_median_sample_local',collapse_test)
    # Fixed split only. Not a full run_primary_repeat; no evaluator or tuning metric invoked.
    y=np.empty(80,dtype=[('event','?'),('time','f8')]);y['event']=rng.random(80)<.65;y['time']=rng.uniform(1,300,80);y_alt=y.copy();y_alt[64:]['event']=~y_alt[64:]['event'];y_alt[64:]['time']+=5000
    mt=h.transform(tr);beta=rng.normal(0,.1,50);src=rng.normal(size=(90,50));cb,_=coral(src,mt,beta,1e-5)
    check('CORAL_training_only_inputs',lambda:close(cb,coral(src,h.transform(tr),beta,1e-5)[0]))
    for label,center in [('B0',np.zeros(50)),('B4',beta)]:
        m=C(10.,center).fit(mt,y[:64]);m2=C(10.,center).fit(mt,y_alt[:64]);check(label+'_fixed_split_outcome_mutation',lambda:(close(m.beta_,m2.beta_),close(m.predict(h.transform(te)),m2.predict(h.transform(te)))));check(label+'_heldout_covariate_mutation',lambda:close(m.predict(h.transform(te))[:1],m.predict(h.transform(alt))[:1]))
    for label,b in [('B2',beta),('B3',cb)]:check(label+'_heldout_covariate_mutation',lambda:close((h.transform(te)@b)[:1],(h.transform(alt)@b)[:1]))
    return {'status':'PASS_SYNTHETIC_TRANSFORM_EVIDENCE_HOLD_CLINICAL_LOCK','archive_sha256':sha(Path(path).read_bytes()),'source_sha256':{k:sha(v) for k,v in blobs.items()},'environment':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},'tests':checks,'scope':'Synthetic fixed split only; no scikit-survival evaluator, full CV run, source 03b, historical contracts or real patient data.'}
if __name__=='__main__':print(json.dumps(audit(sys.argv[1]),indent=2))
