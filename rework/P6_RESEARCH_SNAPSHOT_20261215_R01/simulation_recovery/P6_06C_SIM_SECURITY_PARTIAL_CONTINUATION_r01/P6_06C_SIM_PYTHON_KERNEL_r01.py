"""Python-only model kernel, function bodies copied verbatim from frozen r02 and its joint module.
No CoxRTL imports, no R code, no external author code or network calls.
"""
from __future__ import annotations
import os, sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
sys.dont_write_bytecode=True
import argparse, pathlib, tempfile, time, re
from types import SimpleNamespace
import numpy as np
from P6_06C_SIM_PARTIAL_AUDIT_r01 import GROUPS, OK, need, read, filehash as fh, atomic_json, utc, rowid
P=pathlib.Path
OUTCOMES=('target_train_time','target_train_event','target_test_time','target_test_event','test_row_id')
OLD_METHODS=GROUPS['python'][:8]
NEW_METHODS=GROUPS['python'][8:]
utility=None
j=None

def bind_utility(module):
    global utility,j
    utility=module
    j=SimpleNamespace(utility=utility, OLD_METHODS=OLD_METHODS, NEW_METHODS=NEW_METHODS, gate_record=gate_record, validate_arrays=validate_arrays)

def gate_record(x,t,y,src,seed):
    # Same mathematical policy as utility.gate; retain action, evidence, reasons.
    f=utility.folds(y,seed,3);diff=[];nf=0
    try:
        for k in range(3):
            tr=f!=k;g=utility.folds(y[tr],seed+1+k,2 if y.sum()==10 else 3)
            m0=utility.tune(x[tr],t[tr],y[tr],g);m3=utility.tune(x[tr],t[tr],y[tr],g,src,False)
            nf+=m0['fits']+m3['fits'];diff.append(utility.validate(x,t,y,tr,m3,src)-utility.validate(x,t,y,tr,m0,None))
        val=float(sum(diff)/y.sum());need(np.isfinite(val),'invalid gate evidence')
        return {'action':utility.choose(val),'fits':nf,'reason':'VALID_EVIDENCE','evidence_nats_per_event':val,'decision_fold':f.tolist()}
    except Exception as e:
        if not utility.recoverable(e):raise
        return {'action':'M0','fits':nf,'reason':'INVALID_EVIDENCE:'+str(e),'evidence_nats_per_event':None,'decision_fold':f.tolist()}

def validate_arrays(pred,rec,expected):
    need(set(rec)==set(expected) and set(pred)<=set(expected),'method ledger incomplete')
    for k,v in rec.items():
        accepted=v['status'] in ('VALID_TECHNICAL_FIT','RETURNED_UNCERTIFIED_DENSITY')
        need((k in pred)==accepted,'status/prediction mismatch '+k)
        if accepted:need(np.asarray(pred[k]).shape==(500,) and np.isfinite(pred[k]).all(),'invalid array '+k)

def expected_eval_arrays(d):
    a={k:np.asarray(d[k]) for k in OUTCOMES[:-1]};a['test_row_id']=np.arange(500,dtype=np.int32);return a

def original_prediction(old,tech,d,r,args):
    # Verify the locked original array before any reuse; NEVER retrain original M0/M2.
    base=args.old_run/'replicates'/rowid(r);rec=read(base/'RECEIPT.json');oldrow={k:r[k] for k in rec['row']}
    need(rec['row']==oldrow,'old receipt row'); old.receipt(base,oldrow)
    lock=(args.old_lock_entries if hasattr(args,'old_lock_entries') else read(args.old_run/'PREDICTION_LOCK.json')['rows'])[rowid(r)];need(lock=={'receipt_sha256':fh(base/'RECEIPT.json'),'arrays_sha256':rec['arrays_sha256']},'old receipt lock')
    need(rec['arrays_sha256'] is not None,'old whole-draw arrays missing')
    diag=rec['diagnostics'];need(old.hash_arrays(d)==diag['generator_digest'],'generator replay mismatch')
    tr=tech.training_only(d);need(old.hash_arrays({k:getattr(tr,k) for k in tech.TrainingOnly.__dataclass_fields__})==diag['training_digest'],'training replay mismatch')
    with np.load(base/'arrays.npz',allow_pickle=False) as a:
        need(all(np.array_equal(a[k],v) for k,v in expected_eval_arrays(d).items()),'old test identity mismatch');pred={k[5:]:a[k].copy() for k in a.files if k.startswith('pred_')}
    need(set(pred)==set(diag['prediction_methods']),'old methods mismatch')
    return pred,diag,lock

def source_only(old,c,tech,d,source_seed,torch,diag,pred,state=None):
    if 'M1_POS' not in pred:return None,None
    tr=tech.training_only(d)
    def tens(x,dtype=torch.float32):return torch.as_tensor(x,dtype=dtype,device='cpu').unsqueeze(0)
    xs,_,_,_=c.standardize_train_test(tens(tr.X_source));ts,es=tens(tr.source_time),tens(tr.source_event)
    if state is not None:
        model=state['model'];old.numeric(*[v.detach().numpy() for v in model.state_dict().values()])
    else:
        model,loss=c.train_source_mlp(xs,ts,es,epochs=c.SOURCE_MLP_EPOCHS,lr=c.SOURCE_MLP_LR,weight_decay=c.SOURCE_MLP_WEIGHT_DECAY,init_seed=source_seed)
        c.freeze_module(model);old.numeric(loss,*[v.detach().numpy() for v in model.state_dict().values()])
    before=old.state_hash(model)
    need(before==diag['source_digest'],'locked source network replay mismatch')
    mp=c.build_mapping_matrix(tens(tr.mapping_index,torch.long),50)
    def source(train,other):
        with torch.no_grad():
            z,zo,_,_=c.standardize_train_test(tens(train),tens(other));a=model(c.align_target_to_source(z,mp)).numpy()[0].copy();bb=model(c.align_target_to_source(zo,mp)).numpy()[0].copy() if len(other) else np.empty(0,dtype=np.float32);return a,bb
    _,s=source(tr.X_target_train,d['X_target_test']);need(np.array_equal(s,pred['M1_POS']),'locked source prediction replay mismatch')
    return source,lambda:need(old.state_hash(model)==before,'frozen source mutated')

def python_group(args,grid,old,tech,c,d,r,torch):
    state=None
    if r['origin']=='LOCKED_06B':pred,diag,oldlock=original_prediction(old,tech,d,r,args)
    else:
        tr=tech.training_only(d);state,diag=old.train_components(grid,tech,c,tr,int(r['target_model_seed'])-20,int(r['split_seed']),int(r['permutation_seed']),torch);pred,reasons=old.predict_components(c,state,diag,d['X_target_test'],torch);diag['unavailable']=reasons;diag['source_digest']=state.get('source_digest');oldlock=None
    rec={k:{'status':'VALID_TECHNICAL_FIT','origin':r['origin']} if k in pred else {'status':'UNAVAILABLE','reason':diag.get('unavailable',{}).get(k,diag.get('failures',{}).get(k,'MODEL_UNAVAILABLE'))} for k in j.OLD_METHODS}
    tr=tech.training_only(d);x,t,y=tr.X_target_train,tr.target_train_time,tr.target_train_event;src,check=source_only(old,c,tech,d,int(r['source_model_seed']),torch,diag,pred,state)
    f=j.utility.folds(y,int(r['split_seed']),3)
    if 'cv_fold' in diag:need(np.array_equal(f,diag['cv_fold']),'old ridge folds changed')
    for k,sc,pen,lams in [('M3_TARGET_PLUS_SCORE',src,False,j.utility.LAM),('M3_TARGET_PLUS_SCORE_PENALIZED',src,True,j.utility.LAM),('M0_EXPANDED_RIDGE',None,True,j.utility.EXT)]:
        st=time.monotonic()
        if sc is None and k.startswith('M3_'):rec[k]={'status':'UNAVAILABLE','reason':'ORIGINAL_SOURCE_UNAVAILABLE'};continue
        try:
            q=j.utility.tune(x,t,y,f,sc,pen,lams);_,z=j.utility.design(x,d['X_target_test'],sc);p=z@q['beta'];need(p.shape==(500,) and np.isfinite(p).all(),'nonfinite prediction');pred[k]=p;rec[k]={'status':'VALID_TECHNICAL_FIT','seconds':time.monotonic()-st,'lambda':q['lambda'],'cv_scores':q['scores'].tolist(),'fits':q['fits'],'max_grad':q['max_grad']}
        except Exception as exc:
            if not j.utility.recoverable(exc):raise
            rec[k]={'status':'UNAVAILABLE','reason':str(exc)}
    st=time.monotonic();g=j.gate_record(x,t,y,src,int(r['gate_seed'])) if src is not None else {'action':'M0','reason':'INVALID_EVIDENCE:ORIGINAL_SOURCE_UNAVAILABLE','fits':0,'evidence_nats_per_event':None}
    chosen='M0_TUNED_RIDGE' if g['action']=='M0' else 'M3_TARGET_PLUS_SCORE';g.update(chosen=chosen,seconds=time.monotonic()-st,status='VALID_TECHNICAL_FIT' if chosen in pred else 'UNAVAILABLE')
    if chosen in pred:pred['M4_UTILITY_GATE']=pred[chosen].copy()
    else:g['reason']+='; FINAL_SELECTED_MODEL_UNAVAILABLE'
    rec['M4_UTILITY_GATE']=g
    if check:check()
    return pred,rec,{'old_diagnostics':diag,'old_lock_entry':oldlock,'generator_digest':old.hash_arrays(d)},expected_eval_arrays(d)

def checkpoint(parent,r,group,pred,rec,meta,outcomes=None,stage='SCIENTIFIC_FIT'):
    parent.mkdir(parents=True,exist_ok=True);dest=parent/group;need(not dest.exists(),'committed group exists');j.validate_arrays(pred,rec,GROUPS[group]);need(outcomes is None if group!='python' else outcomes is not None,'outcomes group')
    tmp=P(tempfile.mkdtemp(prefix='.pending_'+group+'_',dir=parent));a=tmp/'PREDICTIONS.npz'
    with a.open('xb') as f:np.savez_compressed(f,**pred);f.flush();os.fsync(f.fileno())
    if outcomes is not None:
        with (tmp/'OUTCOMES.npz').open('xb') as f:np.savez_compressed(f,**outcomes);f.flush();os.fsync(f.fileno())
    payload={'row':r,'group':group,'stage':stage,'methods':rec,'metadata':meta,'prediction_sha256':fh(a),'outcomes_sha256':fh(tmp/'OUTCOMES.npz') if outcomes is not None else None,'utc':utc()}
    atomic_json(tmp/'RECEIPT.json',payload);verify_group(tmp,r,group,stage)
    # Single-writer flock + directory rename; incomplete directories never replace complete groups.
    need(not dest.exists(),'checkpoint race');tmp.rename(dest);return verify_group(dest,r,group,stage)

def verify_group(path,r,group,stage='SCIENTIFIC_FIT'):
    q=read(path/'RECEIPT.json');need(q['row']==r and q['group']==group and q['stage']==stage,'receipt identity')
    if stage=='SCIENTIFIC_FIT':need(re.fullmatch(r'[0-9a-f]{64}',q['metadata']['generator_digest']) is not None,'generator digest format')
    need(fh(path/'PREDICTIONS.npz')==q['prediction_sha256'],'checkpoint prediction digest');need(all(v['status'] in OK|{'HOLD','UNAVAILABLE'} for v in q['methods'].values()),'unknown method status')
    with np.load(path/'PREDICTIONS.npz',allow_pickle=False) as a:j.validate_arrays(dict(a),q['methods'],GROUPS[group])
    if group=='python':
        need(q['outcomes_sha256'] is not None and fh(path/'OUTCOMES.npz')==q['outcomes_sha256'],'checkpoint outcome digest')
        with np.load(path/'OUTCOMES.npz',allow_pickle=False) as a:
            need(set(a.files)==set(OUTCOMES) and np.array_equal(a['test_row_id'],np.arange(500)),'outcomes identity')
            for k in ('target_train','target_test'):
                t,e=a[k+'_time'],a[k+'_event'];need(t.ndim==1 and t.shape==e.shape and np.isfinite(t).all() and (t>0).all() and np.isin(e,[0,1]).all(),'outcomes values')
            need(int(a['target_train_event'].sum())==int(r['events']) and len(a['target_test_time'])==500,'events or test count')
    else:need(q['outcomes_sha256'] is None and not (path/'OUTCOMES.npz').exists(),'unexpected outcomes')
    return {'receipt_sha256':fh(path/'RECEIPT.json'),'prediction_sha256':q['prediction_sha256'],'outcomes_sha256':q['outcomes_sha256']}

def gen(grid,b,e,r):
    i=int(r['cell'][-3:]);d=grid.generate(b,e,i,int(r['data_root']),int(r['null_source_seed'] or 0));grid.validate_generated(d,i);return d
