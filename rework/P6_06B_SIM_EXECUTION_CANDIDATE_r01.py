#!/usr/bin/env python3
"""06B-SIM end-to-end execution candidate. No scientific run without approved freeze.
Technical mode uses only disjoint technical seeds; generated model scores are never
compared in technical mode. Separate fit and evaluate commands; no scientific retry.
"""
from __future__ import annotations
import argparse, collections, csv, fcntl, hashlib, importlib.metadata as md, importlib.util, json, math, os, platform, subprocess, sys, tempfile, time, traceback, warnings, zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
import numpy as np

HERE=Path(__file__).resolve().parent
TECH_NAME='P6_06B_SIM_INTEGRATED_TECH_r01.py'
TECH_SHA='b2538c4dae1c79b0fbf3d5baa90811fa8507179b8e442223c553b4e91a281153'
SPEC='P6_PROTOCOL_06B_SIM_EXECUTION_SPEC_DRAFT_r03.md'
SPEC_SHA='9ed784c767e667fa070b9b5e5c32f78f687cf165be34565a8531290fff620e26'
REG_SHA='674063e41d347828d56c0e6978047570a719dc810dbaa752915a383eb30135f4'
BOOT_SHA='700a8d2eec7fb2ed92aa472416958197019257408ca0e3b0e3e83456f3d88a6f'
REVIEW_SHA='49ba89a85074fbae390da715f1271281483ca91dfce0d5a8c6891b2a75c253d9'
STATUS='PASS_06B_SIM_EXECUTION_TECH_ONLY_HOLD_APPROVAL'
METHODS=('M0_HIST_B0','M0_TUNED_RIDGE','M1_POS','M1_NEG','M1_TRAIN_SIGN','M1_SIGN_FIXED05','M1_SIGN_CONF','M2_HIST_A1')
REQ_SIM={'numpy':'2.0.2','pandas':'2.3.3','scipy':'1.13.1','torch':'2.8.0'}
REQ_EVAL={'numpy':'2.0.2','pandas':'2.3.3','scipy':'1.13.1','scikit-survival':'0.23.1','scikit-learn':'1.5.2','ecos':'2.0.14'}

def need(ok,msg):
    if not bool(ok): raise RuntimeError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc(): return datetime.now(timezone.utc).isoformat()
def dump(p,obj):
    p=Path(p)
    fd,name=tempfile.mkstemp(prefix='.pending_',dir=p.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:
            json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.link(name,p) # atomic publication without replacing any existing receipt
    finally:
        Path(name).unlink(missing_ok=True)
def read(p): return json.loads(Path(p).read_text())
def git(repo,*a): return subprocess.check_output(['git','-C',str(repo),*a]).decode().strip()
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(s); sys.modules[n]=m; s.loader.exec_module(m); return m
def integrated():
    p=HERE/TECH_NAME; need(sha(p)==TECH_SHA,'integrated module SHA'); return load(p,'p6_integrated_execution')
def record_env(required):
    got={k:md.version(k) for k in required}; need(got==required,'environment mismatch: '+str(got))
    return {'python':sys.version,'platform':platform.platform(),'required':got,'installed':dict(sorted((d.metadata['Name'],d.version) for d in md.distributions() if d.metadata.get('Name')))}
def init_torch():
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    return torch
@contextmanager
def warning_counts():
    counts=collections.Counter()
    with warnings.catch_warnings():
        warnings.simplefilter('always',RuntimeWarning)
        def show(message,category,filename,lineno,file=None,line=None):
            counts[(Path(filename).name,int(lineno),category.__name__,str(message))]+=1
        warnings.showwarning=show
        yield counts

def warn_rows(c): return [dict(file=k[0],line=k[1],category=k[2],message=k[3],count=v) for k,v in sorted(c.items())]
def hash_arrays(items):
    h=hashlib.sha256()
    for k,v in sorted(items.items()):
        a=np.ascontiguousarray(v); h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()
def numeric(*v): need(all(np.isfinite(np.asarray(x)).all() for x in v),'NONFINITE')
def state_hash(s): return hash_arrays({k:v.detach().cpu().numpy() for k,v in s.state_dict().items()})

def train_components(m,tech,c,tr,ms,ss,ps,torch,inject=()):
    """TrainingOnly contains source/target-training arrays; no held-out X/y or truth.
    Separately record model errors. No reruns, no substitution of a failed model.
    """
    state={}; diag={'failures':{},'fit_status':{},'train_c':None,'forced_sign':None,'fixed_action':None,'confidence':None,'ridge_lambda':None,'ridge_solver':None}
    def attempt(k,fn):
        try:
            if k in inject: raise RuntimeError('TECH_INJECTED_FAILURE')
            fn(); diag['fit_status'][k]='PASS'
        except Exception as exc:
            diag['fit_status'][k]='UNAVAILABLE'; diag['failures'][k]=type(exc).__name__+': '+str(exc)
    def tensor(x,dtype=torch.float32): return torch.as_tensor(x,dtype=dtype,device='cpu').unsqueeze(0)
    xt,tt,et=tensor(tr.X_target_train),tensor(tr.target_train_time),tensor(tr.target_train_event)
    xt,_,mu,sd=c.standardize_train_test(xt); mp=c.build_mapping_matrix(tensor(tr.mapping_index,torch.long),50); xa=c.align_target_to_source(xt,mp)
    numeric(xt.numpy(),mu.numpy(),sd.numpy(),xa.numpy(),mp.numpy())
    state.update(mu=mu,sd=sd,mp=mp)
    def hist():
        b,l=c.train_linear_cox(xt,tt,et,center=None,alpha=c.TARGET_B0_ALPHA,epochs=c.LINEAR_EPOCHS_TARGET,lr=c.LINEAR_LR_TARGET,init_seed=ms+20)
        numeric(b.numpy(),l); state['hist']=b
    attempt('M0_HIST_B0',hist)
    def tuned():
        a=m.tuned_ridge(tr.X_target_train,tr.target_train_time,tr.target_train_event,ss)
        numeric(a['beta'],a['mu'],a['sd'],a['cv_scores']); state['ridge']=a; diag['ridge_lambda']=float(a['lambda']); diag['ridge_solver']=a['solver']; diag['cv_scores']=a['cv_scores'].tolist(); diag['cv_fold']=a['fold'].tolist()
    attempt('M0_TUNED_RIDGE',tuned)
    def source():
        xs,_,_,_=c.standardize_train_test(tensor(tr.X_source)); ts,es=tensor(tr.source_time),tensor(tr.source_event)
        model,loss=c.train_source_mlp(xs,ts,es,epochs=c.SOURCE_MLP_EPOCHS,lr=c.SOURCE_MLP_LR,weight_decay=c.SOURCE_MLP_WEIGHT_DECAY,init_seed=ms+100)
        c.freeze_module(model); numeric(loss,*[v.detach().numpy() for v in model.state_dict().values()]); need(all(not p.requires_grad for p in model.parameters()),'source not frozen')
        with torch.no_grad(): risk=model(xa).numpy()[0].copy()
        numeric(risk); state.update(model=model,source_digest=state_hash(model),risk_train=risk)
    attempt('M1_SOURCE',source)
    if 'model' in state:
        def decision():
            hc=tech.harrell_strict(tr.target_train_time,tr.target_train_event,state['risk_train'],np); sign,fixed=tech.decisions(hc)
            diag.update(train_c=hc,forced_sign=sign,fixed_action=fixed)
        attempt('SIGN',decision)
        if diag['forced_sign'] is not None:
            def conf(): diag['confidence']=m.confidence(tr.target_train_time,tr.target_train_event,state['risk_train'],diag['train_c'],ps)
            attempt('CONFIDENCE',conf)
        def head():
            h,loss=c.train_A1_head(state['model'],xa,tt,et); numeric(h.numpy(),loss); need(state_hash(state['model'])==state['source_digest'],'source mutation'); state['head']=h
        attempt('M2_HIST_A1',head)
        need(state_hash(state['model'])==state['source_digest'],'SOURCE_MUTATED_FATAL')
    return state,diag

def predict_components(c,state,diag,x,torch):
    """Inference only. Failure of tuned M0 does not erase successful source scores."""
    pred={}; reasons={}
    def attempt(k,fn):
        try:
            a=np.asarray(fn()); need(a.shape==(len(x),),'prediction shape'); numeric(a); pred[k]=a.copy()
        except Exception as exc: reasons[k]=type(exc).__name__+': '+str(exc)
    with torch.no_grad():
        z=(torch.as_tensor(x,dtype=torch.float32).unsqueeze(0)-state['mu'])/state['sd']; xa=c.align_target_to_source(z,state['mp'])
        if 'hist' in state: attempt('M0_HIST_B0',lambda:torch.einsum('rnp,rp->rn',z,state['hist']).numpy()[0])
        if 'ridge' in state:
            r=state['ridge']; attempt('M0_TUNED_RIDGE',lambda:((x-r['mu'])/r['sd'])@r['beta'])
        if 'model' in state:
            attempt('M1_POS',lambda:state['model'](xa).numpy()[0]);
            if 'M1_POS' in pred: pred['M1_NEG']=-pred['M1_POS']
            if 'head' in state: attempt('M2_HIST_A1',lambda:c.predict_A1(state['model'],state['head'],xa).numpy()[0])
            need(state_hash(state['model'])==state['source_digest'],'SOURCE_MUTATED_FATAL')
    for k,act in [('M1_TRAIN_SIGN',diag['forced_sign']),('M1_SIGN_FIXED05',diag['fixed_action']),('M1_SIGN_CONF',None if diag['confidence'] is None else diag['confidence']['action'])]:
        dep='M0_TUNED_RIDGE' if act=='M0' else 'M1_'+act if act in ('POS','NEG') else None
        if dep in pred: pred[k]=pred[dep].copy()
        else: reasons[k]='DEPENDENCY_UNAVAILABLE:'+str(dep)
    for k in METHODS:
        if k not in pred: reasons.setdefault(k,diag['failures'].get(k,diag['failures'].get('M1_SOURCE','MODEL_UNAVAILABLE')))
    need(set(pred).isdisjoint(reasons) and set(pred)|set(reasons)==set(METHODS),'method accounting')
    return pred,reasons

def fit_one(m,tech,b,c,e,row,torch,inject=()):
    i=int(row['cell'].split('_')[-1]); root=int(row['data_root']); ms=int(row['target_model_seed'])-20
    need(int(row['source_model_seed'])==ms+100,'model seed mapping')
    d=m.generate(b,e,i,root,int(row['null_source_seed'] or 0)); m.validate_generated(d,i)
    tr=tech.training_only(d); state,diag=train_components(m,tech,c,tr,ms,int(row['split_seed']),int(row['permutation_seed']),torch,inject)
    pred,reasons=predict_components(c,state,diag,d['X_target_test'],torch)
    a={k:d[k] for k in ('target_train_time','target_train_event','target_test_time','target_test_event','beta_source','beta_target','causal_mask','transportable_mask')}
    if 'parent_beta_source' in d: a['parent_beta_source']=d['parent_beta_source']
    a['test_row_id']=np.arange(500,dtype=np.int32)
    a.update({'pred_'+k:v for k,v in pred.items()}); numeric(*a.values())
    return a,dict(diag,unavailable=reasons,prediction_methods=sorted(pred),generator_digest=hash_arrays(d),training_digest=hash_arrays({k:getattr(tr,k) for k in tech.TrainingOnly.__dataclass_fields__}),source_digest=state.get('source_digest'))

def rowid(row): return row['cell']+'_'+str(int(row['replicate'])).zfill(3)
def rows(p):
    with Path(p).open(newline='') as f: return list(csv.DictReader(f,delimiter='\t'))
def validate_registry(run):
    need(sha(run/'CANDIDATE_SEED_REGISTRY.tsv')==REG_SHA and sha(run/'CANDIDATE_BOOTSTRAP_REGISTRY.tsv')==BOOT_SHA,'registry mismatch')
    rr=rows(run/'CANDIDATE_SEED_REGISTRY.tsv'); need(len(rr)==9000 and len({rowid(r) for r in rr})==9000,'registry rows'); return rr

def entry(dir,row,a,diag,counts):
    """Atomic per-file publication in a unique started directory. Receipt written last."""
    p=dir/'arrays.npz'; digest=None
    if a is not None:
        with (dir/'arrays.tmp').open('xb') as f: np.savez_compressed(f,**a)
        (dir/'arrays.tmp').rename(p); digest=sha(p)
    dump(dir/'RECEIPT.json',{'row':row,'status':'RECORDED' if a is not None else 'UNAVAILABLE','arrays_sha256':digest,'diagnostics':diag,'warnings':warn_rows(counts),'recorded_utc':utc()})
def receipt(dir,row):
    rec=read(dir/'RECEIPT.json'); need(rec['row']==row,'receipt registry mismatch')
    if rec['arrays_sha256'] is not None: need(sha(dir/'arrays.npz')==rec['arrays_sha256'],'array digest mismatch')
    return rec

def lock_predictions(run,rr):
    manifest={}
    for row in rr:
        d=run/'replicates'/rowid(row); rec=receipt(d,row); manifest[rowid(row)]={'receipt_sha256':sha(d/'RECEIPT.json'),'arrays_sha256':rec['arrays_sha256']}
    dump(run/'PREDICTION_LOCK.json',{'freeze_sha256':sha(run/'FREEZE.json'),'seed_sha256':REG_SHA,'rows':manifest,'locked_utc':utc(),'scientific_metrics_computed':False})
def verify_lock(run,rr):
    lock=read(run/'PREDICTION_LOCK.json'); need(lock['freeze_sha256']==sha(run/'FREEZE.json') and lock['seed_sha256']==REG_SHA,'lock parent')
    need(set(lock['rows'])=={rowid(r) for r in rr},'incomplete prediction lock')
    for row in rr:
        d=run/'replicates'/rowid(row); rec=receipt(d,row); need(lock['rows'][rowid(row)]=={'receipt_sha256':sha(d/'RECEIPT.json'),'arrays_sha256':rec['arrays_sha256']},'tampered prediction lock')

# Independent scoring process. All metrics use the official reference on identical support.
def score_one(ev,a,rec,reference,Surv):
    diag=rec['diagnostics']; pred={k[5:]:v for k,v in a.items() if k.startswith('pred_')}; need(set(pred)==set(diag['prediction_methods']),'method manifest')
    need(np.array_equal(a['test_row_id'],np.arange(500)),'row identity')
    t,e,tt,ee=(a[k] for k in ('target_train_time','target_train_event','target_test_time','target_test_event'))
    for k,v in pred.items(): need(v.shape==(500,) and np.isfinite(v).all(),'invalid risk '+k)
    if 'M1_POS' in pred and 'M1_NEG' in pred: need(np.array_equal(pred['M1_NEG'],-pred['M1_POS']),'sign negation')
    conf=diag['confidence'];
    for k,act in [('M1_TRAIN_SIGN',diag['forced_sign']),('M1_SIGN_FIXED05',diag['fixed_action']),('M1_SIGN_CONF',None if conf is None else conf['action'])]:
        dep='M0_TUNED_RIDGE' if act=='M0' else 'M1_'+act if act in ('POS','NEG') else None
        if k in pred: need(dep in pred and np.array_equal(pred[k],pred[dep]),'policy routing mismatch')
    s=ev.evaluation_support(t,e,tt,ee); vals={k:None for k in METHODS}; reason=dict(diag['unavailable'])
    if s.status=='PASS':
        train=Surv.from_arrays(np.asarray(e,dtype=bool),np.asarray(t,dtype=float)); test=Surv.from_arrays(np.asarray(ee,dtype=bool),np.asarray(tt,dtype=float))
        for k,v in pred.items():
            local=ev.uno_on_support(s,v); official=float(reference(train,test,np.asarray(v,dtype=float),tau=s.tau,tied_tol=ev.TOL)[0]); need(math.isfinite(official) and abs(official-local)<=1e-12,'UNO_REFERENCE_MISMATCH:'+k); vals[k]=official
    else:
        for k in pred: reason[k]=s.status
    p,n,m0,forced,conf_c=[vals[k] for k in ('M1_POS','M1_NEG','M0_TUNED_RIDGE','M1_TRAIN_SIGN','M1_SIGN_CONF')]
    pm=None; pm0=None; regret=None; creg=None; wrong=None; tie=None; upm=None
    if p is not None and n is not None:
        need(abs(p+n-1)<=1e-12,'sign symmetry'); pm=max(p,n); tie=abs(p-n)<=ev.ORACLE_TIE
        if forced is not None:
            regret=max(0.,pm-forced); wrong=None if tie else bool(diag['forced_sign']!=('POS' if p>n else 'NEG'))
        if m0 is not None:
            pm0=max(pm,m0); upm=pm-m0
            if conf_c is not None: creg=max(0.,pm0-conf_c)
    return dict(status=s.status,tau=s.tau,g_tau=s.g_tau,uno=vals,unavailable=reason,pm=pm,pm0=pm0,utility_pm=upm,sign_regret=regret,confidence_regret=creg,wrong_sign=wrong,tie=tie,forced_sign=diag['forced_sign'],fixed_action=diag['fixed_action'],confidence_action=None if conf is None else conf['action'],confidence_reason=None if conf is None else conf['reason'],train_c=diag['train_c'],ridge_lambda=diag['ridge_lambda'])

def summarize(ev,m,metrics,boots):
    """Single primary CI; all other intervals descriptive. No formal secondary tests."""
    by=collections.defaultdict(list)
    for r in metrics: by[r['row']['cell']].append(r['metrics'])
    def rate(x,N):
        a=[v for v in x if v is not None]; n=len(a); k=sum(bool(v) for v in a); return {'n':n,'count':k,'rate':k/n if n else None,'full_grid_bounds':[k/N,(k+N-n)/N]}
    result=[]; cells=[]
    for r in boots:
        vals=by[r['cell']]; need(len(vals)==500,'cell denominator'); a=[x['uno'][r['method']] for x in vals]; b=[x['uno'][r['reference']] for x in vals]
        paired=ev.paired_summary(a,b,int(r['seed']),expected=500); d=[u-v if u is not None and v is not None else None for u,v in zip(a,b)]; valid=[x for x in d if x is not None]
        result.append(dict(r,primary=r['cell']=='SIM06_005' and r['index']=='0',interval_role='PRIMARY' if r['cell']=='SIM06_005' and r['index']=='0' else 'DESCRIPTIVE',paired=paired,median=float(np.median(valid)) if valid else None,mean_loss=float(np.mean([max(0.,-v) for v in valid])) if valid else None,any_deterioration=rate([None if x is None else x<0 for x in d],500),negative_transfer=rate([None if x is None else x<=-.02 for x in d],500),catastrophic=rate([None if x is None else x<=-.05 for x in d],500)))
    for cell,vals in sorted(by.items()):
        def mean(k,lo=0.,hi=1.):
            a=[x[k] for x in vals if x[k] is not None]; n=len(a)
            return {'n':n,'mean':float(np.mean(a)) if a else None,'full_grid_bounds':[(sum(a)+(500-n)*lo)/500,(sum(a)+(500-n)*hi)/500]}
        transferred=[x['confidence_action'] in ('POS','NEG') if x['confidence_action'] is not None else None for x in vals]
        high=[x['utility_pm']<=-.02 if x['utility_pm'] is not None else None for x in vals if x['confidence_action'] in ('POS','NEG')]
        wrong=[x for x in vals if x['wrong_sign'] is True]; margins=[2*x['pm']-1 for x in wrong]
        known_ties=sum(x['tie'] is True for x in vals)
        known_signs=[x['wrong_sign'] for x in vals if x['wrong_sign'] is not None]
        denom=500-known_ties
        cells.append({'cell':cell,'n_planned':500,'n_metric_support':sum(x['status']=='PASS' for x in vals),'sign_regret':mean('sign_regret'),'confidence_regret':mean('confidence_regret'),'utility_pm':mean('utility_pm',-1.,1.),'wrong_sign_nontied':rate(known_signs,denom) if denom else None,'wrong_sign_over_all':rate([False if x['tie'] is True else x['wrong_sign'] for x in vals],500),'test_ties':rate([x['tie'] for x in vals],500),'wrong_sign_margin_conditional':float(np.mean(margins)) if margins else None,'gate_coverage':rate(transferred,500),'gate_fallback':rate([None if v is None else not v for v in transferred],500),'gate_reasons':dict(collections.Counter(x['confidence_reason'] or 'UNAVAILABLE' for x in vals)),'confident_but_both_orientations_harmful':rate(high,len(high)) if high else None,'confident_and_harmful_over_all':rate([None if tr is None or (tr and x['utility_pm'] is None) else bool(tr and x['utility_pm']<=-.02) for tr,x in zip(transferred,vals)],500),'ridge_lambda_counts':dict(collections.Counter(str(x['ridge_lambda']) for x in vals)),'method_availability':{k:sum(x['uno'][k] is not None for x in vals) for k in METHODS}})
    return result,cells

def missing_metrics(rec,reason):
    d=rec.get('diagnostics',{}); conf=d.get('confidence')
    return dict(status=reason,tau=None,g_tau=None,uno={k:None for k in METHODS},unavailable={k:reason for k in METHODS},pm=None,pm0=None,utility_pm=None,sign_regret=None,confidence_regret=None,wrong_sign=None,tie=None,forced_sign=d.get('forced_sign'),fixed_action=d.get('fixed_action'),confidence_action=None if conf is None else conf['action'],confidence_reason=None if conf is None else conf['reason'],train_c=d.get('train_c'),ridge_lambda=d.get('ridge_lambda'))

@contextmanager
def exclusive(run):
    with (run/'.execution.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); yield

def source_args(args): return argparse.Namespace(repo=args.repo,source_export=args.source_export)
def checked_spec(repo):
    p=repo/'protocols'/SPEC; need(sha(p)==SPEC_SHA,'execution specification SHA mismatch'); return p

def tech_checks(args,m,tech,b,c,e,torch,out):
    checks=[]
    for i in (0,5,14,17):
        ev,reg,null=m.GRID[i]; ms=1511000000+1000*i; ss=1521000000+100*i
        row={'cell':f'SIM06_{i:03d}','replicate':'0','data_root':str(1501000000+i),'target_model_seed':str(ms+20),'source_model_seed':str(ms+100),'split_seed':str(ss+1),'permutation_seed':str(ss+2),'null_source_seed':str(ss+3) if null else ''}
        d=m.generate(b,e,i,int(row['data_root']),ss+3); tr=tech.training_only(d); original=m.fit_all(tech,c,tr,ms,ss+1,ss+2,torch); expected=m.infer(tech,c,original,d['X_target_test'],torch)
        a,diag=fit_one(m,tech,b,c,e,row,torch); need(not diag['unavailable'],'complete technical predictions'); need(all(np.array_equal(a['pred_'+k],v) for k,v in expected.items()),'success-path mismatch with validated integrated code')
        if i==5:
            a2,d2=fit_one(m,tech,b,c,e,row,torch,inject=('M0_TUNED_RIDGE',)); need('pred_M0_TUNED_RIDGE' not in a2 and all(np.array_equal(a2['pred_'+k],expected[k]) for k in ('M0_HIST_B0','M1_POS','M1_NEG','M1_TRAIN_SIGN','M2_HIST_A1')),'failure isolation')
            if d2['confidence']['action']=='M0': need('pred_M1_SIGN_CONF' not in a2,'failed fallback must be unavailable')
            # Modify held-out data: fitted component digests and diagnostics must not change.
            s1,d1=train_components(m,tech,c,tr,ms,ss+1,ss+2,torch); changed={k:v.copy() for k,v in d.items()}; changed['X_target_test']*=0; changed['target_test_event']=1-changed['target_test_event']; s2,dx=train_components(m,tech,c,tech.training_only(changed),ms,ss+1,ss+2,torch)
            need(d1==dx and state_hash(s1['model'])==state_hash(s2['model']) and np.array_equal(s1['hist'].numpy(),s2['hist'].numpy()) and np.array_equal(s1['head'].numpy(),s2['head'].numpy()) and np.array_equal(s1['ridge']['beta'],s2['ridge']['beta']),'heldout isolation')
        checks.append({'cell':row['cell'],'status':'PASS','success_path_matches_integrated':True,'failure_isolation_checked':i==5,'heldout_isolation_checked':i==5})
    # Technical receipt / tamper rejection using only artificial arrays.
    d=out/'receipt_fixture'; d.mkdir(); rr={'cell':'FIXTURE_000','replicate':'0'}; entry(d,rr,{'toy':np.array([1.,2.])},{},collections.Counter()); receipt(d,rr)
    with (d/'arrays.npz').open('ab') as f:f.write(b'tamper')
    try: receipt(d,rr)
    except RuntimeError: pass
    else: raise RuntimeError('tampering not detected')
    # Verify a complete two-row lock then tamper with a receipt; no scientific registry opened.
    fixture=out/'lock_fixture'; fixture.mkdir(); (fixture/'replicates').mkdir(); dump(fixture/'FREEZE.json',{'artificial':True})
    rr=[{'cell':'FIXTURE_001','replicate':str(i)} for i in range(2)]
    for row in rr:
        d=fixture/'replicates'/rowid(row); d.mkdir(); entry(d,row,{'toy':np.arange(3)} if row['replicate']=='0' else None,{},collections.Counter())
    lock_predictions(fixture,rr); verify_lock(fixture,rr)
    with (fixture/'replicates'/rowid(rr[1])/'RECEIPT.json').open('a') as f:f.write(' ')
    try: verify_lock(fixture,rr)
    except RuntimeError: pass
    else: raise RuntimeError('lock tampering not detected')
    # Aggregate a synthetic 500-replicate fixture, with an unavailable primary pair and test ties.
    ev=m.checked_module(m.EVAL); good=missing_metrics({},'ARTIFICIAL'); good.update(status='PASS',uno={k:.6 for k in METHODS},pm=.65,pm0=.65,utility_pm=.05,sign_regret=.05,confidence_regret=.05,wrong_sign=True,tie=False,confidence_action='POS',confidence_reason='TRANSFER',ridge_lambda=1.)
    good['uno']['M1_TRAIN_SIGN']=.65
    # Use an explicitly artificial seed disjoint from all frozen scientific namespaces.
    fixture_metrics=[{'row':{'cell':'SIM06_005'},'metrics':good} for _ in range(499)]+[{'row':{'cell':'SIM06_005'},'metrics':missing_metrics({},'ARTIFICIAL_MISSING')}]
    contrasts,cells=summarize(ev,m,fixture_metrics,[{'cell':'SIM06_005','index':'0','method':'M1_TRAIN_SIGN','reference':'M0_TUNED_RIDGE','seed':'1539000000'}])
    need(contrasts[0]['primary'] and contrasts[0]['paired']['n_paired']==499 and abs(contrasts[0]['paired']['mean']-.05)<1e-12 and cells[0]['gate_coverage']['n']==499,'summary fixture')
    return checks

def artificial_evaluation(m):
    from sksurv.metrics import concordance_index_ipcw
    from sksurv.util import Surv
    ev=m.checked_module(m.EVAL); ref=m.reference_tests()
    # Artificial fixed score arrays, no generated-model metrics.
    t=np.array([1.,2.,3.,4.,5.]); e=np.array([1,0,1,1,1]); tt=np.linspace(.5,6,500); ee=np.ones(500,dtype=int); p=-tt; base=np.sin(tt)
    a={'target_train_time':t,'target_train_event':e,'target_test_time':tt,'target_test_event':ee,'test_row_id':np.arange(500)}; pred=dict(zip(METHODS,[base,base,p,-p,p,base,base,p])); a.update({'pred_'+k:v for k,v in pred.items()}); diag={'prediction_methods':list(pred),'unavailable':{},'forced_sign':'POS','fixed_action':'M0','confidence':{'action':'M0','reason':'INSUFFICIENT_SIGN_EVIDENCE'},'train_c':.52,'ridge_lambda':1.}
    v=score_one(ev,a,{'diagnostics':diag},concordance_index_ipcw,Surv); need(v['status']=='PASS' and v['sign_regret']==0 and v['confidence_regret']>=0,'artificial score evaluation')
    # Unavailable tuned model and dependent fallbacks: retain M1 and historical M2.
    for k in ('M0_TUNED_RIDGE','M1_SIGN_FIXED05','M1_SIGN_CONF'): a.pop('pred_'+k); diag['prediction_methods'].remove(k); diag['unavailable'][k]='ARTIFICIAL_UNAVAILABLE'
    v=score_one(ev,a,{'diagnostics':diag},concordance_index_ipcw,Surv); need(v['uno']['M1_POS'] is not None and v['uno']['M0_TUNED_RIDGE'] is None and v['utility_pm'] is None,'partial method metric support')
    return {'environment':record_env(REQ_EVAL),'reference_tests':ref,'artificial_execution_cases':2,'status':'PASS_ARTIFICIAL_EXECUTION_EVALUATION'}

def pack(out,prefix,names):
    files=[out/n for n in names]; sums=out/'SHA256SUMS.txt'; sums.write_text(''.join(sha(f)+'  '+f.name+'\n' for f in files)); z=out/(prefix+'_review.zip')
    with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as h:
        for f in files+[sums]: h.write(f,f.name)
    with zipfile.ZipFile(z) as h: need(h.testzip() is None,'ZIP CRC')
    return z

def technical(args,m):
    args.out_root.mkdir(parents=True,exist_ok=True); out=Path(tempfile.mkdtemp(prefix='P6_06B_SIM_EXECUTION_TECH_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_',dir=args.out_root)); report={'status':'HOLD','scientific_seeds_used':0,'generated_model_metrics_opened':False,'candidate_sha256':sha(__file__),'integrated_sha256':TECH_SHA,'started':utc()}
    with warning_counts() as counts:
        try:
            tech=m.checked_module(m.TECH); torch=init_torch(); report['environment']=record_env(REQ_SIM) if not args.source_export else {'local_export_only':True,'python':sys.version}
            with tempfile.TemporaryDirectory() as tmp:
                b,c,e=tech.verify_source(source_args(args),Path(tmp),report)
                report['checks']=tech_checks(args,m,tech,b,c,e,torch,out); report['artifact_tamper_checks']=2; report['aggregation_fixture_checks']=1
            if not args.source_export:
                need(sha(args.repo/'protocols'/m.AMEND)==m.AMEND_SHA,'amendment SHA'); report['spec_sha256']=sha(checked_spec(args.repo)); report['head']=git(args.repo,'rev-parse','HEAD'); p=subprocess.run([str(args.eval_python),str(Path(__file__).resolve()),'--artificial-reference'],capture_output=True,text=True); (out/'REF_STDERR.txt').write_text(p.stderr); (out/'REF_STDOUT.txt').write_text(p.stdout); need(p.returncode==0,'reference subprocess failed'); report['reference']=json.loads(p.stdout); need(report['reference']['status']=='PASS_ARTIFICIAL_EXECUTION_EVALUATION','reference status')
            report['status']=STATUS if not args.source_export else 'PASS_LOCAL_EXPORT_TECH_ONLY_HOLD_MAC_REFERENCE'
        except Exception as exc: report['error']=repr(exc); (out/'ERROR.txt').write_text(traceback.format_exc())
    report['warnings']=warn_rows(counts); report['finished']=utc(); dump(out/'SUMMARY.json',report); (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes()); names=[p.name for p in out.iterdir() if p.is_file()]; z=pack(out,out.name,names); print(report['status']); print('REVIEW_ZIP:',z); return 0 if report['status'].startswith('PASS') else 1

def source_fingerprints(args,m):
    repo=args.repo; need(git(repo,'branch','--show-current')=='ieee-rework','branch'); need(not git(repo,'status','--porcelain'),'commit candidate, spec and integrated runner first; clean tree required'); git(repo,'merge-base','--is-ancestor',m.DRAFT_COMMIT,'HEAD')
    files={f'rework/{Path(__file__).name}':sha(__file__),f'rework/{TECH_NAME}':TECH_SHA,f'protocols/{SPEC}':sha(checked_spec(repo)),f'protocols/{m.AMEND}':m.AMEND_SHA}
    files.update({f'rework/{n}':v for n,v in m.EXPECTED.items()}); files.update({f'protocols/{n}':v for n,v in m.checked_module(m.TECH).PROTOCOLS.items()})
    for rel,d in files.items(): need(sha(repo/rel)==d and hashlib.sha256(subprocess.check_output(['git','-C',str(repo),'show','HEAD:'+rel])).hexdigest()==d,'committed digest mismatch '+rel)
    return files

def read_tech_review(path):
    with zipfile.ZipFile(path) as z:
        need(z.testzip() is None,'review CRC'); lines=z.read('SHA256SUMS.txt').decode().splitlines(); seen=set()
        for l in lines:
            digest,name=l.split('  ',1); need(name not in seen and hashlib.sha256(z.read(name)).hexdigest()==digest,'review hash'); seen.add(name)
        need(seen==set(z.namelist())-{'SHA256SUMS.txt'},'review inventory'); return json.loads(z.read('SUMMARY.json'))

def freeze(args,m):
    need(args.approve=='APPROVE_06B_SIM_9000_PRESPECIFIED_DRAWS','explicit author approval required'); need(args.tech_review is not None,'technical review required')
    files=source_fingerprints(args,m); r=read_tech_review(args.tech_review); need(len(r['checks'])==4 and all(x['status']=='PASS' for x in r['checks']) and r['artifact_tamper_checks']==2 and r['aggregation_fixture_checks']==1 and r['reference']['status']=='PASS_ARTIFICIAL_EXECUTION_EVALUATION','technical coverage'); need(r['status']==STATUS and r['candidate_sha256']==sha(__file__) and r['spec_sha256']==files['protocols/'+SPEC] and not r['generated_model_metrics_opened'] and r['scientific_seeds_used']==0,'candidate technical review mismatch')
    simenv=record_env(REQ_SIM); need(simenv==r['environment'],'simulation environment changed since tech')
    p=subprocess.run([str(args.eval_python),str(Path(__file__).resolve()),'--environment-only'],capture_output=True,text=True,check=True); evalenv=json.loads(p.stdout); need(evalenv==r['reference']['environment'],'evaluation environment changed since tech')
    args.out_root.mkdir(parents=True,exist_ok=True); run=Path(tempfile.mkdtemp(prefix='P6_06B_SIM_SCIENTIFIC_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_',dir=args.out_root)); (run/'replicates').mkdir(); (run/'TECH_REVIEW_RECEIPT.json').write_text(json.dumps(r,indent=2)+'\n')
    tech=m.checked_module(m.TECH); rec={}
    with tempfile.TemporaryDirectory() as tmp:
        b,c,e=tech.verify_source(source_args(args),Path(tmp),rec); manifest=run/'HISTORICAL_RECIPE_MANIFEST.tsv'; manifest.write_bytes(subprocess.check_output(['git','-C',str(args.repo),'show',m.BASE+':simulations/05b/scenario_recipe_manifest.tsv'])); audit=m.registry(b,manifest,run)
    validate_registry(run)
    # Additional audit of 05c data-root-offset streams from the recovered source, not all historical runs.
    explicit={int(row[k]) for row in rows(run/'CANDIDATE_SEED_REGISTRY.tsv') for k in ('data_root','target_model_seed','source_model_seed','split_seed','permutation_seed','null_source_seed') if row[k]}
    explicit.update(int(r['seed']) for r in rows(run/'CANDIDATE_BOOTSTRAP_REGISTRY.tsv'))
    hist=[20260831+int(r['scenario_index'])*1000003+j for r in rows(manifest) for j in range(int(r['replicates']))]; hist.extend(930000000+i*10000+j for i in range(12) for j in range(500))
    offsets={r+d for r in hist for d in (7000003,8000003,9000001)}; need(not explicit.intersection(offsets),'historical derived seed collision'); audit['historical_offset_ids_checked']=len(offsets); audit['historical_offset_collisions']=0
    dump(run/'FREEZE.json',{'status':'APPROVED_LOCAL_EXECUTION_FREEZE','approval':args.approve,'utc':utc(),'commit':git(args.repo,'rev-parse','HEAD'),'files':files,'registry_sha256':REG_SHA,'bootstrap_sha256':BOOT_SHA,'seed_audit':audit,'sim_env':simenv,'eval_env':evalenv,'tech_review_sha256':sha(args.tech_review),'integrated_mac_review_sha256':REVIEW_SHA,'local_timestamp_not_external_preregistration':True}); print('PASS_06B_SIM_LOCAL_FREEZE'); print('RUN_DIR:',run); print('FREEZE_SHA256:',sha(run/'FREEZE.json'))

def verify_frozen(args,m,mode):
    run=args.run; need(run is not None,'--run required'); f=read(run/'FREEZE.json'); need(f['status']=='APPROVED_LOCAL_EXECUTION_FREEZE' and f['approval']=='APPROVE_06B_SIM_9000_PRESPECIFIED_DRAWS','not approved'); need(f['files']==source_fingerprints(args,m) and f['commit']==git(args.repo,'rev-parse','HEAD'),'commit/file changes'); env=record_env(REQ_SIM if mode=='fit' else REQ_EVAL); need(env==f['sim_env' if mode=='fit' else 'eval_env'],'frozen environment mismatch'); return validate_registry(run)

def scientific_fit(args,m):
    run=args.run
    with exclusive(run):
        rr=verify_frozen(args,m,'fit'); need(not (run/'PREDICTION_LOCK.json').exists(),'predictions already locked'); tech=m.checked_module(m.TECH); torch=init_torch(); rec={}
        with tempfile.TemporaryDirectory() as tmp:
            b,c,e=tech.verify_source(source_args(args),Path(tmp),rec)
            for j,row in enumerate(rr):
                d=run/'replicates'/rowid(row)
                if d.exists():
                    if (d/'RECEIPT.json').exists(): receipt(d,row); continue
                    # Interrupted draw remains in denominator, never refit it selectively.
                    entry(d,row,None,{'fatal':'INTERRUPTED_UNAVAILABLE_NO_RETRY'},collections.Counter()); continue
                d.mkdir(); dump(d/'START.json',{'row':row,'utc':utc()})
                with warning_counts() as w:
                    try: a,diag=fit_one(m,tech,b,c,e,row,torch)
                    except Exception as exc: a=None; diag={'fatal':type(exc).__name__+': '+str(exc)}
                entry(d,row,a,diag,w)
                if (j+1)%100==0 or j+1==len(rr): print('FIT_ATTEMPTS_RECORDED:',j+1,'/',len(rr),flush=True)
        lock_predictions(run,rr); print('PASS_06B_SIM_PREDICTIONS_LOCKED_NO_METRICS'); print('PREDICTION_LOCK_SHA256:',sha(run/'PREDICTION_LOCK.json'))

def scientific_eval(args,m):
    from sksurv.metrics import concordance_index_ipcw
    from sksurv.util import Surv
    run=args.run
    with exclusive(run):
        rr=verify_frozen(args,m,'eval'); verify_lock(run,rr); ev=m.checked_module(m.EVAL)
        need(not (run/'EVALUATION_STARTED.json').exists(),'evaluation already started; preserve old outputs for review'); dump(run/'EVALUATION_STARTED.json',{'utc':utc(),'prediction_lock_sha256':sha(run/'PREDICTION_LOCK.json')})
        out=Path(tempfile.mkdtemp(prefix='P6_06B_SIM_SCIENTIFIC_EVAL_',dir=run)); metrics=[]; errors=[]; wc=collections.Counter()
        with (out/'REPLICATE_METRICS.jsonl').open('x') as f:
            for row in rr:
                d=run/'replicates'/rowid(row); rec=receipt(d,row)
                for w in rec['warnings']: wc[(w['file'],w['line'],w['category'],w['message'])]+=w['count']
                with warning_counts() as counts:
                    if rec['arrays_sha256'] is None: x=missing_metrics(rec,rec['diagnostics'].get('fatal','FIT_UNAVAILABLE'))
                    else:
                        try:
                            with np.load(d/'arrays.npz',allow_pickle=False) as a: x=score_one(ev,dict(a),rec,concordance_index_ipcw,Surv)
                        except Exception as exc: errors.append({'row':row,'error':repr(exc)}); x=missing_metrics(rec,'EVALUATION_HOLD:'+repr(exc))
                obj={'row':row,'metrics':x,'evaluation_warnings':warn_rows(counts)}; f.write(json.dumps(obj,allow_nan=False)+'\n'); metrics.append(obj)
        summary={'status':'HOLD_EVALUATION_REFERENCE_OR_NUMERIC_ERROR' if errors else 'PASS_06B_SIM_EVALUATION_COMPLETE_REPORT_MISSINGNESS','rows':len(rr),'freeze_sha256':sha(run/'FREEZE.json'),'prediction_lock_sha256':sha(run/'PREDICTION_LOCK.json'),'evaluation_errors':len(errors),'secondary_intervals':'DESCRIPTIVE_ONLY','local_finite_test_oracles_only':True}
        if not errors:
            contrasts,cells=summarize(ev,m,metrics,rows(run/'CANDIDATE_BOOTSTRAP_REGISTRY.tsv')); dump(out/'CONTRASTS.json',contrasts); dump(out/'CELLS.json',cells); summary['primary']=next(r for r in contrasts if r['primary'])
        else: summary['metrics_withheld_from_review']=True
        dump(out/'FIT_WARNING_COUNTS.json',warn_rows(wc)); dump(out/'EVALUATION_ERRORS.json',errors); dump(out/'SUMMARY.json',summary)
        for n in ('FREEZE.json','CANDIDATE_SEED_REGISTRY.tsv','CANDIDATE_BOOTSTRAP_REGISTRY.tsv','PREDICTION_LOCK.json'): (out/n).write_bytes((run/n).read_bytes())
        z=pack(out,out.name,[p.name for p in out.iterdir() if p.is_file() and (not errors or p.name!='REPLICATE_METRICS.jsonl')]); dump(run/'EVALUATION_FINISHED.json',{'status':summary['status'],'review_sha256':sha(z),'utc':utc()}); print(summary['status']); print('REVIEW_ZIP:',z); return 1 if errors else 0

def main():
    p=argparse.ArgumentParser(description=__doc__); g=p.add_mutually_exclusive_group(required=True)
    for k in ('technical','artificial-reference','environment-only','freeze','fit','evaluate'): g.add_argument('--'+k,action='store_true')
    p.add_argument('--repo',type=Path,default=Path.home()/'Documents/paper6_cross_species_osteosarcoma'); p.add_argument('--eval-python',type=Path,default=Path.home()/'.venvs/p6_06b_eval/bin/python'); p.add_argument('--out-root',type=Path,default=Path.home()/'P6_NEW_BENCHMARK_RUNS'); p.add_argument('--source-export',type=Path); p.add_argument('--run',type=Path); p.add_argument('--approve'); p.add_argument('--tech-review',type=Path); args=p.parse_args(); m=integrated()
    need(not args.source_export or args.technical,'source export is technical only')
    if args.environment_only: print(json.dumps(record_env(REQ_EVAL))); return 0
    if args.artificial_reference: print(json.dumps(artificial_evaluation(m),allow_nan=False)); return 0
    if args.technical: return technical(args,m)
    if args.freeze: freeze(args,m); return 0
    need(args.run is not None and args.run.is_dir(),'existing --run required')
    if args.fit: scientific_fit(args,m); return 0
    return scientific_eval(args,m)
if __name__=='__main__': raise SystemExit(main())
