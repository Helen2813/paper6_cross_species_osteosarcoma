#!/usr/bin/env python3
"""06C checkpointed execution candidate. Rehearsal opens no scientific metric.
Final candidate r02: science is gated by exact Mac rehearsal, committed sources and explicit approval.
"""
from __future__ import annotations
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
import argparse,collections,csv,fcntl,hashlib,io,itertools,json,math,pathlib,platform,re,shutil,subprocess,tempfile,time,traceback,zipfile
from contextlib import contextmanager
from datetime import datetime,timezone
import numpy as np
import P6_06C_SIM_JOINT_PREDICTION_PREFLIGHT_r01 as j
P=pathlib.Path; HERE=P(__file__).resolve().parent; HOME=P.home(); ROOT=j.ROOT
PREFIX='P6_06C_SIM_EXECUTION_CANDIDATE_R02'
JOINT_NAME='P6_06C_SIM_JOINT_PREDICTION_PREFLIGHT_R01_20261210T212116Z_p7d82azb_review.zip'
JOINT_SHA='3e86417e74322c523ee8ba1a613dffc2718881878572b4be8cdf49efa0c9b792'
REG_SHA='f5e356a9b0d739ef49253db3b69f170de7b64dddf262ca0b051f37f51c9232ee'
SPEC='P6_PROTOCOL_06C_SIM_EXECUTION_SPEC_r02.md'
APPROVAL='APPROVE_06C_5000_ALL_METHODS_R02'
OLD_EVAL_NAME='P6_06B_SIM_SCIENTIFIC_EVAL_RECOVERY_wcunl9nf_review.zip'
OLD_EVAL_SHA=j.RECOVERY_SHA
PARENT_TECH_NAME='P6_06C_SIM_EXECUTION_CANDIDATE_R01_TECH_20261211T155759Z_8u_v1ks4_review.zip'
PARENT_TECH_SHA='c70bf2588aa972310b2b38963c6f9e314fb00252ceb121a23fa22126eeb8cd3e'
GROUPS={'python':j.OLD_METHODS+j.NEW_METHODS,'rtl':tuple(j.RTL_MAP.values()),'lgd':('COXTL_LGD',),'potl':('POTL',)}
METHODS=j.METHODS; OK={'VALID_TECHNICAL_FIT','RETURNED_UNCERTIFIED_DENSITY'}
OUTCOMES=('target_train_time','target_train_event','target_test_time','target_test_event','test_row_id')
need=j.need; sha=j.sha; fh=j.filehash

def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(P(p).read_text())
def rowid(r):return r['cell']+'_'+str(int(r['replicate'])).zfill(3)
def rows(p):return list(csv.DictReader(P(p).open(newline=''),delimiter='\t'))
def atomic_json(p,d):
    p=P(p); fd,n=tempfile.mkstemp(prefix='.pending_',dir=p.parent)
    try:
        with os.fdopen(fd,'w') as f:json.dump(d,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.link(n,p)
    finally:P(n).unlink(missing_ok=True)
def atomic_bytes(p,b):
    p=P(p);fd,n=tempfile.mkstemp(prefix='.pending_',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
        os.link(n,p)
    finally:P(n).unlink(missing_ok=True)
@contextmanager
def exclusive(run):
    with (run/'.execution.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def audit_bundle():
    man={}
    for line in (HERE/'SHA256SUMS.txt').read_text().splitlines():
        h,n=line.split('  ',1);need(P(n).name==n and n not in man and fh(HERE/n)==h,'bundle hash '+n);man[n]=h
    need(P(__file__).name in man and SPEC in man and j.BRIDGE.name in man,'bundle coverage')
    return man

def audit_joint(path):
    with j.open_checked(path,JOINT_SHA) as z:
        r=json.loads(z.read('REPORT.json'));m=json.loads(z.read('TECH_PREDICTION_MANIFEST.json'))
        need(r['status']=='PASS_06C_SIM_JOINT_PREDICTION_PREFLIGHT_ONLY_HOLD_FREEZE' and r['scientific_seeds_used']==0 and not r['scientific_metrics_computed'],'joint status')
        need(m['methods']==list(METHODS) and len(m['rows'])==3,'joint methods')
        for n,entry in m['rows'].items():
            rec=json.loads(z.read(n+'/RECEIPT.json'));data=z.read(n+'/PREDICTIONS.npz')
            need(sha(data)==entry['prediction_sha256']==rec['prediction_sha256'] and sha(z.read(n+'/RECEIPT.json'))==entry['receipt_sha256'],'joint lock')
            with np.load(io.BytesIO(data),allow_pickle=False) as a:j.validate_arrays(dict(a),rec['methods'],METHODS)
        raw=z.read('PROPOSED_SEED_REGISTRY.tsv');need(sha(raw)==REG_SHA,'registry SHA')
    return r,raw

def proposal(raw):
    rr=list(csv.DictReader(io.StringIO(raw.decode()),delimiter='\t'));need(len(rr)==5000 and len({rowid(r) for r in rr})==5000,'registry rows')
    need(collections.Counter(r['origin'] for r in rr)=={'LOCKED_06B':4500,'NEW_R0_ROOT':500},'origins')
    for i in range(20):
        x=[r for r in rr if r['cell']==f'SIM06_{i:03d}'];need([int(r['replicate']) for r in x]==list(range(250)),'cell order')
    return rr

def seed_audit(args,grid,old,b,rr,tmp,old_rows):
    # Audit explicit identifiers, known historical offsets, and the exact old subset.
    by={old.rowid(r):r for r in old_rows};known={int(r[k]) for r in old_rows for k in ('data_root','target_model_seed','source_model_seed','split_seed','permutation_seed','null_source_seed') if r[k]}
    # The 06B bootstrap band is fully reserved, even unused entries.
    known.update(range(1400000000,1400020000))
    manifest=tmp/'scenario_recipe_manifest.tsv';manifest.write_bytes(j.support.git(args.repo,'show',j.support.BASE+':simulations/05b/scenario_recipe_manifest.tsv'))
    hist=[b.stable_seed(20260831,int(r['scenario_index']),k) for r in rows(manifest) for k in range(int(r['replicates']))]
    need(len(hist)==21600,'historical recipe count');hist += [930000000+i*10000+k for i in range(12) for k in range(500)]
    known.update(hist);known.update(v+d for v in hist for d in (7000003,8000003,9000001))
    known.update(20260901+i*100003+d for i in range(180) for d in (0,10,20,30,100,200,300,900));known.update(range(930777001,930778001));known.update(range(931300001,931301001))
    # New seed bands are deliberately above all earlier planned technical bands.
    need(max(known)<1700000000,'unexpected historical namespace')
    added=[];root_ids=[]
    for r in rr:
        i=int(r['cell'][-3:]);ev,reg,null=grid.GRID[i];need(int(r['events'])==ev and r['regime']==('NULL_SOURCE_R2' if null else reg),'grid identity')
        if r['origin']=='LOCKED_06B':need({k:r[k] for k in by[rowid(r)]}==by[rowid(r)],'old row mismatch')
        else:added.extend(int(r[k]) for k in ('data_root','target_model_seed','source_model_seed','split_seed','permutation_seed','null_source_seed') if r[k])
        added.extend(int(r[k]) for k in ('coxrtl_seed','coxtl_seed','potl_seed'));added.extend(int(r['gate_seed'])+d for d in range(4));root_ids.append(int(r['data_root']))
    # Freeze a disjoint bootstrap seed for every pair (incl. certified-only views).
    contrasts=contrast_plan();boots=[]
    for i in range(20):
        for k,(a,b0,view) in enumerate(contrasts):boots.append(dict(cell=f'SIM06_{i:03d}',method=a,reference=b0,view=view,seed=1800000000+i*1000+k))
    added.extend(x['seed'] for x in boots)
    need(len(added)==len(set(added)) and not set(added)&known and len(set(root_ids))==5000,'known RNG overlap')
    need(len({(r,k) for r in root_ids for k in range(5)})==25000,'spawn-key identity')
    return {'new_identifiers':len(added),'known_old_identifiers':len(known),'known_collisions':0,'planned_roots':len(root_ids),'bootstrap_rows':len(boots),'limitation':'Known explicit and recovered offsets only; deliberate old-data reuse. Distinct PRNG identities are not proof of output independence.'},boots

def contrast_plan():
    out=[(m,'M0_TUNED_RIDGE','AS_RETURNED') for m in METHODS if m!='M0_TUNED_RIDGE']
    # Direct paired comparisons of M4 with every modern inductive competitor and M3.
    out += [('M4_UTILITY_GATE',m,'AS_RETURNED') for m in ('M3_TARGET_PLUS_SCORE','COXTL_NAIVE','COXTL_LGD','COXRTL_AUTHOR_IND','COXRTL_CERTIFIED_IND','POTL')]
    out += [(m,'M0_TUNED_RIDGE','CERTIFIED_ONLY') for m in ('COXRTL_AUTHOR_IND','COXRTL_AUTHOR_TRANS')]
    out += [('M4_UTILITY_GATE','COXRTL_AUTHOR_IND','CERTIFIED_ONLY')]
    return out

def env(args,old):
    s=old.record_env(old.REQ_SIM)
    py=str(args.eval_python);p=subprocess.run([py,'-c','import sys,json,platform,importlib.metadata as m; print(json.dumps(dict(python=sys.version,platform=platform.platform(),installed={d.metadata["Name"]:d.version for d in m.distributions() if d.metadata.get("Name")})))'],capture_output=True,text=True,check=True)
    e=json.loads(p.stdout);need(all(e['installed'].get(k)==v for k,v in old.REQ_EVAL.items()),'evaluation dependencies')
    rscript=shutil.which('Rscript');need(rscript,'Rscript unavailable')
    renv=r_environment(); p=subprocess.run([rscript,'--vanilla','-e','pk<-c("survival","glmnet","rms","Hmisc","Rcpp","RcppArmadillo","jsonlite","foreach"); v<-setNames(lapply(pk,function(x)as.character(packageVersion(x))),pk); cat(jsonlite::toJSON(list(R=R.version.string,packages=v,libPaths=.libPaths(),platform=R.version$platform),auto_unbox=TRUE))'],env=renv,capture_output=True,text=True,check=True);r=json.loads(p.stdout)
    return {'sim':s,'eval':e,'R':r,'Rscript':str(P(rscript).resolve())}
def r_environment():
    e=dict(os.environ);e['R_LIBS_USER']=os.pathsep.join(str(p) for p in (HOME/'Documents/P6_R_LIBS_06C',HOME/'Documents/P6_R_LIBS_4_6') if p.exists());return e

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

# The checkpoint format is intentionally independent of the legacy adapter metadata.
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

def collect_lock(run,rr,stage='SCIENTIFIC_FIT'):
    result={}
    for r in rr:
        dr=run/'draws'/rowid(r);result[rowid(r)]={g:verify_group(dr/g,r,g,stage) for g in GROUPS}
    return result

def make_fake_row(i,events):return dict(cell=f'SIM06_{i:03d}',replicate='0',events=str(events),origin='TECH_REPLAY')
def artificial_outcomes(events):return {'target_train_time':np.arange(1,events+3,dtype=float),'target_train_event':np.array([1]*events+[0,0]),'target_test_time':np.arange(1,501,dtype=float),'target_test_event':np.tile([0,1],250),'test_row_id':np.arange(500,dtype=np.int32)}
def fixture_checkpoint(joint,tmp):
    checks=[];run=tmp/'fixture';(run/'draws').mkdir(parents=True);rr=[]
    with zipfile.ZipFile(joint) as z:
        for i,events in [(1,10),(5,29),(19,150)]:
            r=make_fake_row(i,events);rr.append(r);d=run/'draws'/rowid(r);q=json.loads(z.read(f'cell{i:02d}/RECEIPT.json'))
            with np.load(io.BytesIO(z.read(f'cell{i:02d}/PREDICTIONS.npz')),allow_pickle=False) as a:p=dict(a)
            for g,ks in GROUPS.items():
                # Reuse already checked technical predictions; synthetic survival arrays, no performance calculation.
                if g=='potl':
                    d.mkdir(exist_ok=True);orphan=d/'.pending_potl_interrupted';orphan.mkdir();(orphan/'partial').write_bytes(b'partial');need(not (d/g).exists(),'pending mistaken for completed');checks.append('interruption distinguished')
                checkpoint(d,r,g,{k:p[k] for k in ks if k in p},{k:q['methods'][k] for k in ks},{'fixture':True},artificial_outcomes(events) if g=='python' else None,'TECH_REPLAY')
            checks.append('four committed groups')
    lock=collect_lock(run,rr,'TECH_REPLAY');need(lock==collect_lock(run,rr,'TECH_REPLAY'),'lock repeat');checks.append('repeat lock identical')
    r=rr[0];d=run/'draws'/rowid(r)
    try:checkpoint(d,r,'potl',{}, {'POTL':{'status':'HOLD'}},{},None,'TECH_REPLAY')
    except RuntimeError:checks.append('no overwrite')
    else:raise RuntimeError('overwrite allowed')
    p=d/'rtl'/'PREDICTIONS.npz';p.write_bytes(p.read_bytes()+b'changed')
    try:collect_lock(run,rr,'TECH_REPLAY')
    except RuntimeError:checks.append('tamper detected')
    else:raise RuntimeError('tampering ignored')
    return checks

def prepare(args,old,grid,b,tmp,joint,raw):
    rr=proposal(raw);need(fh(args.old_run/'FREEZE.json')==j.utility.FREEZE_SHA and fh(args.old_run/'PREDICTION_LOCK.json')==j.utility.LOCK_SHA,'old parent hashes');oldrows=old.validate_registry(args.old_run);old.verify_lock(args.old_run,oldrows)
    audit,boots=seed_audit(args,grid,old,b,rr,tmp,oldrows);return rr,audit,boots


def old_reference(args,rr):
    """Only previously published-in-project 06B metrics, never used for new fitting."""
    p=j.locate(OLD_EVAL_NAME,OLD_EVAL_SHA,args.archive_dir)
    with j.open_checked(p,OLD_EVAL_SHA) as z:
        need(sha(z.read('FREEZE.json'))==j.utility.FREEZE_SHA and sha(z.read('PREDICTION_LOCK.json'))==j.utility.LOCK_SHA,'06B evaluation parents')
        summary=json.loads(z.read('SUMMARY.json'));need(summary['status']=='PASS_06B_SIM_EVALUATION_COMPLETE_REPORT_MISSINGNESS','06B eval status')
        a=[json.loads(line) for line in z.read('REPLICATE_METRICS.jsonl').splitlines()]
        ref={rowid(x['row']):x for x in a};need(len(a)==len(ref)==9000,'06B metric coverage')
        subset={}
        for r in rr:
            if r['origin']!='LOCKED_06B':continue
            q=ref[rowid(r)]
            need(q['row']=={k:r[k] for k in q['row']},'06B metric row changed')
            need(set(q['metrics']['uno'])==set(j.OLD_METHODS),'06B metric methods')
            subset[rowid(r)]=q['metrics']
    need(len(subset)==4500,'06B metric subset')
    return subset

def parent_rehearsal(args,raw):
    p=j.locate(PARENT_TECH_NAME,PARENT_TECH_SHA,args.archive_dir)
    with j.open_checked(p,PARENT_TECH_SHA) as z:
        t=json.loads(z.read('REPORT.json'))
        need(t['status']=='PASS_06C_EXECUTION_CHECKPOINT_REHEARSAL_ONLY_HOLD_APPROVAL' and t['scientific_seeds_used']==0 and not t['scientific_metrics_computed'],'parent technical status')
        need(z.read('PROPOSED_SEED_REGISTRY.tsv')==raw,'parent registry changed')
        # Model adapters must remain identical to the previous Mac rehearsal.
        for n,h in t['bundle'].items():
            if n.endswith(('.py','.R')) and not n.startswith(('LOCAL_TEST_DRIVER','P6_06C_SIM_EXECUTION_CANDIDATE')):
                need(fh(HERE/n)==h,'previously verified adapter changed '+n)
        return t

def compare_old_metric(m,q):
    need(m['support']==q['status'],'06B metric support changed')
    checks=0
    for k in ('tau','g_tau'):
        a,b=m[k],q[k]
        need((a is None and b is None) or (a is not None and b is not None and abs(a-b)<=1e-12*max(1.,abs(b))),'06B support value changed '+k)
    for k in j.OLD_METHODS:
        a,b=m['uno'][k],q['uno'][k]
        need((a is None and b is None) or (a is not None and b is not None and abs(a-b)<=1e-12),'06B metric changed '+k)
        checks+=1
    return checks

def metadata_score(m,rec,diag):
    """Retain decisions independently of prediction availability."""
    conf=diag.get('confidence') or {}
    m['actions']={'M1_TRAIN_SIGN':diag.get('forced_sign'),
                  'M1_SIGN_FIXED05':diag.get('fixed_action'),
                  'M1_SIGN_CONF':conf.get('action'),
                  'M4_UTILITY_GATE':m['m4_action']}
    m['m4_evidence_nats_per_event']=rec['M4_UTILITY_GATE'].get('evidence_nats_per_event')
    m['ridge_lambda']=diag.get('ridge_lambda')
    m['method_reasons']={}
    for k,v in rec.items():
        if v['status']!='VALID_TECHNICAL_FIT':
            m['method_reasons'][k]=str(v.get('error') or v.get('reason') or ('DENSITY_NOT_CERTIFIED' if v['status']=='RETURNED_UNCERTIFIED_DENSITY' else 'REASON_NOT_RECORDED'))
    return m

def mechanism_summaries(metrics):
    by=collections.defaultdict(list)
    for r in metrics:by[r['row']['cell']].append(r['metrics'])
    out=[];fail=[]
    def mean(v):return None if not v else float(np.mean(v))
    for cell,rr in sorted(by.items()):
        n=len(rr)
        for k in METHODS:
            statuses=collections.Counter(m['statuses'][k] for m in rr)
            reasons=collections.Counter(m.get('method_reasons',{}).get(k,'UNSPECIFIED') for m in rr if m['statuses'][k] not in OK)
            fail.append(dict(cell=cell,method=k,n_planned=n,n_returned=sum(statuses[x] for x in OK),
                             n_certified_or_valid=statuses['VALID_TECHNICAL_FIT'],n_uncertified=statuses['RETURNED_UNCERTIFIED_DENSITY'],
                             n_unavailable=sum(v for x,v in statuses.items() if x not in OK),
                             n_scored=sum(m['uno'][k] is not None for m in rr),statuses=dict(statuses),failure_reasons=dict(reasons)))
        for k in ('M1_TRAIN_SIGN','M1_SIGN_FIXED05','M1_SIGN_CONF','M4_UTILITY_GATE'):
            acc=lambda x:x in ('POS','NEG','M3')
            actions=collections.Counter(str(m['actions'][k]) for m in rr)
            allowed=('M0','M3') if k=='M4_UTILITY_GATE' else ('POS','NEG','M0')
            unknown=sum(m['actions'][k] not in allowed for m in rr)
            accept=[m for m in rr if acc(m['actions'][k])]
            pairs=[m['uno'][k]-m['uno']['M0_TUNED_RIDGE'] for m in accept if m['uno'][k] is not None and m['uno']['M0_TUNED_RIDGE'] is not None]
            up=[m['utility_pm'] for m in accept if m['utility_pm'] is not None]
            allpairs=[m['uno'][k]-m['uno']['M0_TUNED_RIDGE'] for m in rr if m['uno'][k] is not None and m['uno']['M0_TUNED_RIDGE'] is not None]
            dec=len(accept);npair=len(pairs);harm=sum(x<=-.02 for x in pairs);cat=sum(x<=-.05 for x in pairs)
            nh=sum(x<=-.02 for x in up)
            out.append(dict(cell=cell,policy=k,n_planned=n,action_counts=dict(actions),n_action_unknown=unknown,n_accepted=dec,
                acceptance_rate=dec/n,n_accepted_paired=npair,n_accepted_unscored=dec-npair,
                accepted_mean_delta=mean(pairs),accepted_negative_count=int(harm),accepted_catastrophic_count=int(cat),
                accepted_negative_rate=None if not npair else harm/npair,accepted_catastrophic_rate=None if not npair else cat/npair,
                planned_negative_observed_rate=harm/n,planned_negative_upper_bound=(harm+dec-npair+unknown)/n,
                planned_catastrophic_observed_rate=cat/n,planned_catastrophic_upper_bound=(cat+dec-npair+unknown)/n,
                n_accepted_pm_available=len(up),accepted_both_orientations_harm_count=int(nh),
                accepted_both_orientations_harm_rate=None if not up else nh/len(up),
                n_policy_paired=len(allpairs),policy_mean_delta=mean(allpairs),
                policy_negative_count=int(sum(x<=-.02 for x in allpairs)),
                policy_catastrophic_count=int(sum(x<=-.05 for x in allpairs)),
                policy_negative_rate=None if not allpairs else sum(x<=-.02 for x in allpairs)/len(allpairs),
                policy_catastrophic_rate=None if not allpairs else sum(x<=-.05 for x in allpairs)/len(allpairs),
                policy_negative_planned_bounds=[sum(x<=-.02 for x in allpairs)/n,(sum(x<=-.02 for x in allpairs)+n-len(allpairs))/n],
                policy_catastrophic_planned_bounds=[sum(x<=-.05 for x in allpairs)/n,(sum(x<=-.05 for x in allpairs)+n-len(allpairs))/n],
                orientation_diagnostic_not_m3_oracle=(k=='M4_UTILITY_GATE'),
                mean_sign_regret=mean([m['sign_regret'] for m in rr if m['sign_regret'] is not None]),
                mean_utility_pm=mean([m['utility_pm'] for m in rr if m['utility_pm'] is not None])))
    return out,fail

def extra_fixtures(ev):
    a=artificial_outcomes(10);p={k:-np.arange(500,dtype=float) for k in METHODS};p['M1_NEG']=-p['M1_POS'];rec={k:{'status':'VALID_TECHNICAL_FIT'} for k in METHODS}
    rec['M4_UTILITY_GATE'].update(action='M0',chosen='M0_TUNED_RIDGE',reason='ARTIFICIAL')
    m=score(ev,a,p,rec);metadata_score(m,rec,{'forced_sign':'POS','fixed_action':'NEG','confidence':{'action':'M0'},'ridge_lambda':100.})
    q={'status':m['support'],'tau':m['tau'],'g_tau':m['g_tau'],'uno':{k:m['uno'][k] for k in j.OLD_METHODS}}
    need(compare_old_metric(m,q)==8,'old reference fixture');checks=['old metric reference match']
    q['uno']['M0_TUNED_RIDGE']=.123
    try:compare_old_metric(m,q)
    except RuntimeError:checks.append('old reference change rejected')
    else:raise RuntimeError('old reference change accepted')
    # Include two accepted transfers, one unavailable; a fallback is not accepted.
    mm=[]
    for i in range(3):
        v=json.loads(json.dumps(m))
        if i<2:v['actions']['M4_UTILITY_GATE']='M3';v['m4_action']='M3'
        v['uno']['M4_UTILITY_GATE']=.9 if i==0 else None if i==1 else 1.
        if i==1:v['statuses']['M4_UTILITY_GATE']='UNAVAILABLE';v['method_reasons']['M4_UTILITY_GATE']='TEST_FAILURE'
        mm.append({'row':{'cell':'fixture'},'metrics':v})
    mechanisms,failures=mechanism_summaries(mm)
    x=next(v for v in mechanisms if v['policy']=='M4_UTILITY_GATE')
    need(x['n_accepted']==2 and x['n_accepted_paired']==1 and x['accepted_negative_count']==1 and x['planned_negative_upper_bound']==2/3,'accepted harm accounting')
    checks.append('gate missingness and harm bounds')
    y=next(v for v in failures if v['method']=='M4_UTILITY_GATE')
    need(y['n_returned']==2 and y['n_unavailable']==1 and y['failure_reasons']=={'TEST_FAILURE':1},'failure denominator')
    checks.append('method failure accounting')
    return checks



def production_r_replay(args,grid,b,e,old,tmp,joint,en,report_out):
    """Exercise the actual future scientific R-dispatcher on two RESERVED technical draws.
    The prior joint preflight used a separate calling path. Check both a known failure
    and a fully available high-event case, without scoring either.
    """
    work=tmp/'production_r_replay';work.mkdir();(work/'cache').mkdir()
    vendor,_=capture_vendor(args,tmp/'production_vendor')
    result=[]
    with zipfile.ZipFile(joint) as z:
        for i in (1,19):
            r=technical_row(i,grid);q=json.loads(z.read(f'cell{i:02d}/RECEIPT.json'))
            with np.load(io.BytesIO(z.read(f'cell{i:02d}/PREDICTIONS.npz')),allow_pickle=False) as a:
                want={k:a[k].copy() for k in a.files}
            with old.warning_counts() as w:d=gen(grid,b,e,r)
            cdir=work/rowid(r);cdir.mkdir()
            for group in ('rtl','lgd','potl'):
                ad=cdir/('attempt_'+group);ad.mkdir()
                print('TECH_PRODUCTION_R_REPLAY:',r['cell'],group,flush=True)
                try:
                    p,rec,meta=execute_r(args,work,group,i,r,d,vendor,ad,en)
                except Exception:
                    diag=report_out/'production_failure';diag.mkdir(exist_ok=True)
                    for f in (ad/'process.log',ad/'output'/'R_REPORT.json'):
                        if f.is_file():shutil.copyfile(f,diag/(r['cell']+'_'+group+'_'+f.name))
                    raise
                j.validate_arrays(p,rec,GROUPS[group])
                expected={k:want[k] for k in GROUPS[group] if k in want}
                need(set(p)==set(expected),'production R availability mismatch '+group)
                maxdiff=0.
                for k in GROUPS[group]:
                    need(rec[k]['status']==q['methods'][k]['status'],'production R status changed '+k)
                    if k in p:
                        need(np.allclose(p[k],expected[k],rtol=1e-9,atol=1e-9),'production R score changed '+k)
                        maxdiff=max(maxdiff,float(np.max(np.abs(p[k]-expected[k]))))
                    else:
                        need(rec[k].get('error')==q['methods'][k].get('error'),'production R failure changed '+k)
                # Preserve one small proof per group, including failures.
                meta.update(generator_digest=old.hash_arrays(d),warning_types=len(w))
                c=checkpoint(cdir,r,group,p,rec,meta,None,'TECH_PRODUCTION_REPLAY')
                need(c==verify_group(cdir/group,r,group,'TECH_PRODUCTION_REPLAY'),'production replay receipt mismatch')
                result.append(dict(cell=r['cell'],group=group,methods=len(rec),predictions=len(p),
                                   max_abs_score_difference=maxdiff,status_match=True,checkpoint_verified=True))
    need(len(result)==6,'production R replay count')
    return result


def technical(args):
    man=audit_bundle();joint=j.locate(JOINT_NAME,JOINT_SHA,args.archive_dir);report,raw=audit_joint(joint);args.out_root.mkdir(parents=True,exist_ok=True);out=P(tempfile.mkdtemp(prefix=PREFIX+'_TECH_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_',dir=args.out_root));res={'status':'HOLD','scientific_seeds_used':0,'scientific_metrics_computed':False,'bundle':man,'joint_sha256':JOINT_SHA}
    try:
        need(j.support.git(args.repo,'branch','--show-current').decode().strip()=='main','main required')
        with tempfile.TemporaryDirectory() as td:
            tmp=P(td);hist=tmp/'hist';hist.mkdir();grid,old,tech,b,c,e=j.historical(argparse.Namespace(repo=args.repo,deps=None,source_export=None),hist);rr,audit,boots=prepare(args,old,grid,b,tmp,joint,raw);res['seed_audit']=audit;res['parent_rehearsal_sha256']=PARENT_TECH_SHA;parent=parent_rehearsal(args,raw);ref=old_reference(args,rr);res['old_evaluation_reference']={'sha256':OLD_EVAL_SHA,'rows':len(ref),'not_new_metric_computation':True};res['checkpoint_checks']=fixture_checkpoint(joint,tmp);res['environment']=env(args,old);need(res['environment']==parent['environment'],'environment changed since r01');res['replay_checks']=test_replay(args,grid,old,tech,b,c,e,tmp,joint);p=subprocess.run([str(args.eval_python),str(P(__file__).resolve()),'--eval-fixtures','--repo',str(args.repo)],capture_output=True,text=True,check=True);res['evaluation_fixtures']=json.loads(p.stdout)
            # Refit only two reserved technical draws; replay existing R receipts for checkpoint handling.
            v=tmp/'vendor';j.support.VENDOR['POTL']=list(dict.fromkeys(j.support.VENDOR['POTL']+['application/analysis.R']));res['vendor_files']=j.support.vendor_capture(j.support.archive_path(args.intake),v);observed=j.prior_adapter.instrument((v/'POTL/source/application/EM.cpp').read_bytes());need(sha(observed)==report['POTL_observed_cpp_sha256'],'observer identity')
            # Check environment against 06B, and R package versions against the actual joint review.
            fr=read(args.old_run/'FREEZE.json');need(res['environment']['sim']==fr['sim_env'],'simulation environment changed')
            with zipfile.ZipFile(joint) as z: pr=json.loads(z.read('cell19/RECEIPT.json'))['methods']['POTL']
            need(res['environment']['R']['R']==pr['R_version'] and all(res['environment']['R']['packages'][k]==v for k,v in pr['package_versions'].items()),'R environment changed')
            res['production_R_replay']=production_r_replay(args,grid,b,e,old,tmp,joint,res['environment'],out)
            res['status']='PASS_06C_EXECUTION_R02_FINAL_TECH_ONLY_HOLD_APPROVAL';atomic_bytes(out/'PROPOSED_SEED_REGISTRY.tsv',raw);atomic_json(out/'BOOTSTRAP_PLAN.json',boots)
    except Exception:res['status']='HOLD_06C_EXECUTION_CHECKPOINT_REHEARSAL';res['error']=traceback.format_exc();print(res['error'],file=sys.stderr)
    atomic_json(out/'REPORT.json',res);dest=j.support.package(out);print(res['status']);print('REVIEW_ZIP:',dest);return 0 if res['status'].startswith('PASS') else 1

# Exact technical seeds from the earlier preflight, not part of 06C science.
def technical_row(i,grid):
    ev,reg,null=grid.GRID[i];ms=1511000000+1000*i;ss=1521000000+100*i
    return dict(cell=f'SIM06_{i:03d}',events=str(ev),regime='NULL_SOURCE_R2' if null else reg,replicate='0',data_root=str(1501000000+i),target_model_seed=str(ms+20),source_model_seed=str(ms+100),split_seed=str(ss+1),permutation_seed=str(ss+2),null_source_seed=str(ss+3) if null else '',origin='NEW_R0_ROOT',gate_seed=str(1531000000+100*i),coxrtl_seed=str(1542000000+100*i),coxtl_seed=str(1542000001+100*i),potl_seed=str(1542000002+100*i))
def gen(grid,b,e,r):
    i=int(r['cell'][-3:]);d=grid.generate(b,e,i,int(r['data_root']),int(r['null_source_seed'] or 0));grid.validate_generated(d,i);return d

def test_replay(args,grid,old,tech,b,c,e,tmp,joint=None):
    """Test actual source reconstruction and the new-root path without scientific roots."""
    torch=old.init_torch();res=[]
    for i in (1,19):
        r=technical_row(i,grid);d=gen(grid,b,e,r)
        with old.warning_counts() as wc:
            p,q,m,a=python_group(args,grid,old,tech,c,d,r,torch)
        if joint is not None:
            with zipfile.ZipFile(joint) as z:
                with np.load(io.BytesIO(z.read(f'cell{i:02d}/PREDICTIONS.npz')),allow_pickle=False) as f:
                    want={k:f[k] for k in GROUPS['python'] if k in f};need(set(p)==set(want),'technical Python availability changed');need(all(np.array_equal(p[k],v) for k,v in want.items()),'technical Python replay changed')
        # Use a synthetic 06B-format lock of the same *technical* draw. A reused
        # draw must copy M0/M2 verbatim, and reconstruct only the source network.
        orig={k:v for k,v in p.items() if k in j.OLD_METHODS};diag=dict(m['old_diagnostics']);diag.update(generator_digest=old.hash_arrays(d),training_digest=old.hash_arrays({k:getattr(tech.training_only(d),k) for k in tech.TrainingOnly.__dataclass_fields__}),prediction_methods=sorted(orig),unavailable={k:'fixture missing' for k in j.OLD_METHODS if k not in orig})
        fake=tmp/f'old_fixture_{i}';folder=fake/'replicates'/rowid(r);folder.mkdir(parents=True)
        oldrow={k:v for k,v in r.items() if k not in ('origin','gate_seed','coxrtl_seed','coxtl_seed','potl_seed')};a0=dict(a);a0.update({'pred_'+k:v for k,v in orig.items()});old.entry(folder,oldrow,a0,diag,collections.Counter())
        lock={rowid(r):{'receipt_sha256':fh(folder/'RECEIPT.json'),'arrays_sha256':fh(folder/'arrays.npz')}}
        aa=argparse.Namespace(old_run=fake,old_lock_entries=lock);rr=dict(r,origin='LOCKED_06B')
        # The test fails if we accidentally refit original target/source-adaptation components.
        real=old.train_components
        def forbidden(*a,**kw):raise RuntimeError('reused draw must not retrain old baseline')
        old.train_components=forbidden
        try:
            with old.warning_counts() as w:p2,q2,m2,a2=python_group(aa,grid,old,tech,c,d,rr,torch)
        finally:old.train_components=real
        need(set(p)==set(p2) and all(np.array_equal(p[k],p2[k]) for k in p),'reuse/reconstruction not exact');need(all(np.array_equal(a[k],a2[k]) for k in a),'outcome replay')
        res.append({'technical_cell':i,'prediction_count':len(p),'reuse_all_bit_exact':True,'old_baseline_refit_forbidden':True,'matches_Mac_joint_review':joint is not None,'warning_types':len(wc)})
    return res

def capture_vendor(args,tmp,expected=None):
    j.support.VENDOR['POTL']=list(dict.fromkeys(j.support.VENDOR['POTL']+['application/analysis.R']));v=tmp/'vendor';h=j.support.vendor_capture(j.support.archive_path(args.intake),v);ep=v/'POTL/source/application/EM.cpp';observed=j.prior_adapter.instrument(ep.read_bytes());(ep.parent/'EM_observed.cpp').write_bytes(observed)
    record={'vendor_files':h,'POTL_observed_cpp_sha256':sha(observed)}
    if expected is not None:need(record==expected,'vendor source changed')
    return v,record

def protected_files(args,man,commit):
    # Code may be installed directly into main; protect exact blobs, not unrelated future commits.
    repo=args.repo.resolve();here=HERE.resolve();need(here.is_relative_to(repo) if hasattr(here,'is_relative_to') else str(here).startswith(str(repo)+os.sep),'install bundle in repo/rework/06c before freeze')
    files={str((HERE/n).relative_to(repo)):h for n,h in man.items()};files[str((HERE/'SHA256SUMS.txt').relative_to(repo))]=fh(HERE/'SHA256SUMS.txt')
    files.update({'rework/'+n:h for n,h in j.utility.DEPS.items()})
    for n,h in files.items():need(fh(repo/n)==h and sha(j.support.git(repo,'show',commit+':'+n))==h,'uncommitted/changed protected file '+n)
    return files

def freeze(args):
    need(args.approve==APPROVAL,'explicit approval required');need(args.tech_review is not None and args.tech_review_sha256 and fh(args.tech_review)==args.tech_review_sha256,'reviewed preflight archive and its SHA required')
    man=audit_bundle();repo=args.repo.resolve();need(j.support.git(repo,'branch','--show-current').decode().strip()=='main','main required');commit=j.support.git(repo,'rev-parse','HEAD').decode().strip();files=protected_files(args,man,commit)
    with j.open_checked(args.tech_review,args.tech_review_sha256) as z:
        tr=json.loads(z.read('REPORT.json'));tech_raw=z.read('PROPOSED_SEED_REGISTRY.tsv');tech_boot=z.read('BOOTSTRAP_PLAN.json')
    need(tr['status']=='PASS_06C_EXECUTION_R02_FINAL_TECH_ONLY_HOLD_APPROVAL' and tr['bundle']==man and tr['joint_sha256']==JOINT_SHA and tr['scientific_seeds_used']==0 and not tr['scientific_metrics_computed'],'technical report mismatch');need(len(tr['replay_checks'])==2 and all(v['reuse_all_bit_exact'] and v['matches_Mac_joint_review'] for v in tr['replay_checks']),'technical model replay gate')
    need(tr['parent_rehearsal_sha256']==PARENT_TECH_SHA and tr['old_evaluation_reference']=={'sha256':OLD_EVAL_SHA,'rows':4500,'not_new_metric_computation':True},'parent gate')
    need(len(tr['evaluation_fixtures']['final_reporting_fixtures'])==4,'final report fixture gate')
    need(len(tr['production_R_replay'])==6 and all(x['status_match'] and x['checkpoint_verified'] for x in tr['production_R_replay']),'production R replay gate')
    joint=j.locate(JOINT_NAME,JOINT_SHA,args.archive_dir);_,raw=audit_joint(joint);need(tech_raw==raw,'review registry bytes')
    with tempfile.TemporaryDirectory() as td:
        tmp=P(td);hist=tmp/'hist';hist.mkdir();grid,old,tech,b,c,e=j.historical(argparse.Namespace(repo=repo,deps=None,source_export=None),hist);rr,audit,boots=prepare(args,old,grid,b,tmp,joint,raw);en=env(args,old);need(en==tr['environment'],'environment changed since rehearsal');need(audit==tr['seed_audit'] and json.loads(tech_boot)==boots,'registry audit changed');need(len(old_reference(args,rr))==4500,'old evaluation reference');_,vendor=capture_vendor(args,tmp)
    need(vendor['vendor_files']==tr['vendor_files'],'vendor identity')
    args.out_root.mkdir(parents=True,exist_ok=True);run=P(tempfile.mkdtemp(prefix='P6_06C_SIM_SCIENTIFIC_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_',dir=args.out_root));(run/'draws').mkdir();(run/'attempts').mkdir();(run/'cache').mkdir()
    atomic_bytes(run/'SEED_REGISTRY.tsv',raw);atomic_json(run/'BOOTSTRAP_PLAN.json',boots)
    atomic_json(run/'FREEZE.json',{'status':'APPROVED_06C_LOCAL_FREEZE','approval':APPROVAL,'utc':utc(),'commit':commit,'files':files,'bundle':man,'registry_sha256':REG_SHA,'bootstrap_sha256':fh(run/'BOOTSTRAP_PLAN.json'),'old_run':str(args.old_run.resolve()),'old_freeze_sha256':j.utility.FREEZE_SHA,'old_lock_sha256':j.utility.LOCK_SHA,'environment':en,'vendor':vendor,'seed_audit':audit,'technical_review_sha256':args.tech_review_sha256,'joint_review_sha256':JOINT_SHA,'old_evaluation_sha256':OLD_EVAL_SHA,'parent_rehearsal_sha256':PARENT_TECH_SHA,'primary':{'cell':'SIM06_005','method':'M4_UTILITY_GATE','reference':'M0_TUNED_RIDGE','minimum_paired':238},'n_per_cell':250,'scientific_metrics_computed':False,'local_timestamp_not_external_preregistration':True})
    atomic_bytes(run/'FREEZE.sha256',(fh(run/'FREEZE.json')+'\n').encode());print('PASS_06C_SIM_LOCAL_FREEZE');print('RUN_DIR:',run);print('FREEZE_SHA256:',fh(run/'FREEZE.json'))

def verify_frozen(args):
    run=args.run;need(run is not None,'--run required');f=read(run/'FREEZE.json');need((run/'FREEZE.sha256').read_text().strip()==fh(run/'FREEZE.json'),'freeze receipt mismatch');need(f['old_evaluation_sha256']==OLD_EVAL_SHA and f['parent_rehearsal_sha256']==PARENT_TECH_SHA,'freeze lineage');need(f['status']=='APPROVED_06C_LOCAL_FREEZE' and f['approval']==APPROVAL,'missing freeze approval');need(f['bundle']==audit_bundle() and f['files']==protected_files(args,f['bundle'],f['commit']),'frozen code changed');j.support.git(args.repo,'merge-base','--is-ancestor',f['commit'],'HEAD');need(fh(run/'SEED_REGISTRY.tsv')==REG_SHA==f['registry_sha256'] and fh(run/'BOOTSTRAP_PLAN.json')==f['bootstrap_sha256'],'frozen registry changed');args.old_run=P(f['old_run']);need(fh(args.old_run/'FREEZE.json')==f['old_freeze_sha256'] and fh(args.old_run/'PREDICTION_LOCK.json')==f['old_lock_sha256'],'old freeze changed');return f,proposal((run/'SEED_REGISTRY.tsv').read_bytes())

def parse_bridge(folder,method,i,seed,ev):
    rr=read(folder/'R_REPORT.json');need(rr['cell']==i and rr['method']==method and rr['seed']==seed and not rr['heldout_outcomes_used'],'bridge identity');need(rr['status'] in ('HOLD','VALID_TECHNICAL_FIT'),'unknown bridge status')
    if rr['status']=='VALID_TECHNICAL_FIT':
        b=j.cert.binary_read(folder/'beta.bin',(50,));p=j.cert.binary_read(folder/'score.bin',(500,));need(np.allclose(p,ev@b,rtol=1e-9,atol=1e-9),'R coefficient projection');rr['beta_sha256']=fh(folder/'beta.bin');rr['score_sha256']=fh(folder/'score.bin');return rr,p
    need(not (folder/'beta.bin').exists() and not (folder/'score.bin').exists(),'rejected fit leaked score');error=rr.get('error','')
    # Fail closed on unexpected interface/infrastructure errors, rather than silently scoring missing.
    if method=='CoxTL_LGD':
        known=('no valid selected CV candidate','selected CV fit invalid','selected CV or final Cox fit convergence warning','invalid final Cox fit','density optimization failed','invalid weights')
        replacement=(error.startswith('replacement has ') and (rr.get('cv') or {}).get('finite_candidate_means')==0)
        need(error in known or replacement,'unclassified CoxTL error: '+error)
    else:need(error in ('source EM did not pass','no fully converged tuning candidate','final POTL EM did not pass','invalid source probabilities','invalid risk prediction'),'unclassified POTL error: '+error)
    return rr,None

def execute_r(args,run,group,i,r,d,v,attempt,en):
    inp=attempt/'inputs';j.support.csv_inputs(d,inp);ev=j.rtl.get_X(inp)[2];out=attempt/'output';out.mkdir();pred={};rec={};meta={};rs=en['Rscript'];r_env=r_environment()
    if group=='rtl':
        wd=attempt/'weights';meta['independent_weights']=j.rtl.create_weights(inp,wd,i);seed=int(r['coxrtl_seed'])
        j.r_run([rs,'--vanilla',str(j.rtl.R),str(v),str(inp),str(wd),str(out),str(seed)],r_env,attempt/'process.log',300)
        report,arr,checks=j.rtl.parse_outputs(out,seed,wd);meta['pair_checks']=checks
        need(report['r_version']==en['R']['R'] and report['glmnet']==en['R']['packages']['glmnet'],'R environment changed')
        for mode,k in j.RTL_MAP.items():
            q=report['rows'][mode];rec[k]=q
            if mode in arr:
                b,p=arr[mode];need(np.allclose(p,ev@b,atol=1e-9,rtol=1e-9),'CoxRTL projection');pred[k]=p
            else:need(q.get('error') in ('glmnet optimization/CV failed','invalid coefficients','invalid score','convergence warning','author density invalid'),'unclassified CoxRTL error: '+str(q.get('error')))
    else:
        method='CoxTL_LGD' if group=='lgd' else 'POTL_FULL';seed=int(r['coxtl_seed' if group=='lgd' else 'potl_seed'])
        j.r_run([rs,'--vanilla',str(j.BRIDGE),str(v),str(inp),method,str(seed),str(out/'R_REPORT.json'),str(run/'cache'),str(i)],r_env,attempt/'process.log',3600 if group=='potl' else 300)
        q,p=parse_bridge(out,method,i,seed,ev);need(q['R_version']==en['R']['R'] and all(en['R']['packages'][k]==v for k,v in q['package_versions'].items()),'R environment changed');k=GROUPS[group][0];rec[k]=q
        if p is not None:pred[k]=p
    # The unchanged R harness uses legacy technical-status field names, including
    # technical_only on its bridge. The outer receipt is the scientific stage authority.
    meta['adapter_report_sha256']=fh(out/'R_REPORT.json');return pred,rec,meta

def fit(args):
    f,rr=verify_frozen(args);run=args.run;need(not (run/'PREDICTION_LOCK.json').exists(),'already locked');groups=tuple(GROUPS) if args.phase=='all' else ('python','rtl','lgd') if args.phase=='core' else ('potl',)
    with exclusive(run):
        with tempfile.TemporaryDirectory() as td:
            tmp=P(td);hist=tmp/'hist';hist.mkdir();grid,old,tech,b,c,e=j.historical(argparse.Namespace(repo=args.repo,deps=None,source_export=None),hist);need(env(args,old)==f['environment'],'frozen environment changed');oldrows=old.validate_registry(args.old_run);old.verify_lock(args.old_run,oldrows);args.old_lock_entries=read(args.old_run/'PREDICTION_LOCK.json')['rows'];v,_=capture_vendor(args,tmp,f['vendor']);torch=old.init_torch();recorded=0
            for idx,r in enumerate(rr):
                parent=run/'draws'/rowid(r);todo=[]
                for g in groups:
                    if (parent/g).exists():verify_group(parent/g,r,g);recorded+=1
                    else:todo.append(g)
                if todo:
                    with old.warning_counts() as wc:d=gen(grid,b,e,r)
                    digest=old.hash_arrays(d)
                    if r['origin']=='LOCKED_06B':original_prediction(old,tech,d,r,args) # identity only; do not fit old methods
                    if (parent/'python').exists():need(read(parent/'python'/'RECEIPT.json')['metadata']['generator_digest']==digest,'replayed generator changed')
                    for g in todo:
                        # An incomplete invocation is infrastructure history, not a completed fit.
                        # Preserve its START receipt/log, repeat same seed on explicit resume, never replace a committed method group.
                        ad=run/'attempts'/rowid(r)/g;ad.mkdir(parents=True,exist_ok=True);a=P(tempfile.mkdtemp(prefix='attempt_',dir=ad));atomic_json(a/'START.json',{'row':r,'group':g,'utc':utc()});st=time.monotonic()
                        try:
                            with old.warning_counts() as w:
                                if g=='python':pred,rec,meta,outcomes=python_group(args,grid,old,tech,c,d,r,torch)
                                else:pred,rec,meta=execute_r(args,run,g,int(r['cell'][-3:]),r,d,v,a,f['environment']);outcomes=None
                            meta.update(generator_digest=digest,warnings=old.warn_rows(w),generator_warnings=old.warn_rows(wc),attempt=str(a.relative_to(run)),seconds=time.monotonic()-st)
                            checkpoint(parent,r,g,pred,rec,meta,outcomes);atomic_json(a/'FINISH.json',{'status':'COMMITTED','utc':utc()});recorded+=1
                            # Inputs and generated temporary binary arrays can be recreated; keep original R report and logs.
                            for p in (a/'inputs',a/'weights'):
                                if p.exists():shutil.rmtree(p)
                            if (a/'output').exists():
                                for p in (a/'output').glob('*.bin'):p.unlink()
                        except BaseException as exc:
                            if not (a/'FINISH.json').exists():atomic_json(a/'FINISH.json',{'status':'INTERRUPTED_OR_UNCLASSIFIED_HOLD','error':repr(exc),'utc':utc()})
                            raise
                if (idx+1)%25==0 or idx+1==len(rr):print('GROUPS_RECORDED:',recorded,'/',len(rr)*len(groups),'DRAW:',idx+1,'/',len(rr),flush=True)
    print('PASS_06C_PHASE_RECORDED_NO_METRICS',args.phase);print('RUN_DIR:',run)

def lock(args):
    f,rr=verify_frozen(args);run=args.run
    with exclusive(run):
        need(not (run/'PREDICTION_LOCK.json').exists(),'lock already exists');entries=collect_lock(run,rr)
        for r in rr:
            p=run/'draws'/rowid(r);dig={read(p/g/'RECEIPT.json')['metadata']['generator_digest'] for g in GROUPS};need(len(dig)==1,'group data mismatch')
        atomic_json(run/'PREDICTION_LOCK.json',{'freeze_sha256':fh(run/'FREEZE.json'),'registry_sha256':REG_SHA,'rows':entries,'locked_utc':utc(),'scientific_metrics_computed':False})
    print('PASS_06C_PREDICTIONS_LOCKED_NO_METRICS');print('PREDICTION_LOCK_SHA256:',fh(run/'PREDICTION_LOCK.json'))

def score(ev,outcomes,pred,rec,official=None,Surv=None):
    t,e,tt,ee=(outcomes[k] for k in OUTCOMES[:4]);s=ev.evaluation_support(t,e,tt,ee);vals={k:None for k in METHODS}
    if s.status=='PASS':
        if official is not None:tr=Surv.from_arrays(np.asarray(e,dtype=bool),np.asarray(t,dtype=float));te=Surv.from_arrays(np.asarray(ee,dtype=bool),np.asarray(tt,dtype=float))
        for k,v in pred.items():
            a=ev.uno_on_support(s,v)
            if official is not None:
                b=float(official(tr,te,np.asarray(v,dtype=float),tau=s.tau,tied_tol=ev.TOL)[0]);need(math.isfinite(b) and abs(a-b)<=1e-12,'Uno reference mismatch '+k);a=b
            vals[k]=a
    a,b,m0,sign=(vals[k] for k in ('M1_POS','M1_NEG','M0_TUNED_RIDGE','M1_TRAIN_SIGN'));pm=None if a is None or b is None else max(a,b)
    if pm is not None:need(abs(a+b-1)<=1e-12,'sign symmetry')
    if 'M4_UTILITY_GATE' in pred:need(np.array_equal(pred['M4_UTILITY_GATE'],pred[rec['M4_UTILITY_GATE']['chosen']]),'M4 routing')
    return dict(support=s.status,tau=s.tau,g_tau=s.g_tau,uno=vals,statuses={k:v['status'] for k,v in rec.items()},m4_action=rec['M4_UTILITY_GATE']['action'],m4_reason=rec['M4_UTILITY_GATE']['reason'],pm=pm,utility_pm=None if pm is None or m0 is None else pm-m0,sign_regret=None if pm is None or sign is None else pm-sign)

def summarize(ev,metrics,boots):
    cells=[];cons=[]
    by=collections.defaultdict(list)
    for r in metrics:by[r['row']['cell']].append(r['metrics'])
    for row in boots:
        c,a,b,view=(row[k] for k in ('cell','method','reference','view'));rr=by[c];need(len(rr)==250,'incomplete cell');x=[];y=[]
        for m in rr:
            valid=view!='CERTIFIED_ONLY' or all(m['statuses'][k]!='RETURNED_UNCERTIFIED_DENSITY' for k in (a,b))
            x.append(m['uno'][a] if valid else None);y.append(m['uno'][b] if valid else None)
        q=ev.paired_summary(x,y,int(row['seed']),expected=250);diff=np.array([u-v for u,v in zip(x,y) if u is not None and v is not None]);n=len(diff)
        q.update(row);q['negative_transfer_count']=int((diff<=-.02).sum());q['catastrophic_transfer_count']=int((diff<=-.05).sum());q['negative_transfer_rate']=None if not n else q['negative_transfer_count']/n;q['catastrophic_transfer_rate']=None if not n else q['catastrophic_transfer_count']/n
        primary=(c,a,b,view)==('SIM06_005','M4_UTILITY_GATE','M0_TUNED_RIDGE','AS_RETURNED');q['primary']=primary
        if primary:
            ci=q['bootstrap_ci95'];q['decision']='INCONCLUSIVE_COMPLETENESS' if n<238 or ci is None else 'POSITIVE' if ci[0]>0 else 'NEGATIVE' if ci[1]<0 else 'INCONCLUSIVE_INTERVAL'
        cons.append(q)
    for c,rr in sorted(by.items()):
        for k in METHODS:
            v=[m['uno'][k] for m in rr if m['uno'][k] is not None];st=collections.Counter(m['statuses'][k] for m in rr)
            cells.append(dict(cell=c,method=k,n_planned=len(rr),n_scored=len(v),mean_uno=None if not v else float(np.mean(v)),fit_statuses=dict(st),gate_action_counts=dict(collections.Counter(m['m4_action'] for m in rr)) if k=='M4_UTILITY_GATE' else None))
    return cells,cons

def evaluate(args):
    import importlib.metadata as md
    from sksurv.metrics import concordance_index_ipcw
    from sksurv.util import Surv
    f,rr=verify_frozen(args);run=args.run;need(md.version('scikit-survival')=='0.23.1','evaluation version');want=f['environment']['eval'];got={d.metadata['Name']:d.version for d in md.distributions() if d.metadata.get('Name')};need(got==want['installed'] and sys.version==want['python'] and platform.platform()==want['platform'],'evaluation environment changed')
    ev=j.support.load(args.repo/'rework/P6_06B_SIM_EVAL_CONTRACT_r01.py','p6_06c_eval');need(ev.metric_fixture_tests(True)=={'analytic':18,'reference':70,'registry_analysis':6},'Uno reference tests')
    with exclusive(run):
        l=read(run/'PREDICTION_LOCK.json');need(l['freeze_sha256']==fh(run/'FREEZE.json') and l['registry_sha256']==REG_SHA and l['rows']==collect_lock(run,rr),'prediction lock mismatch')
        out=run/'evaluation';out.mkdir(exist_ok=True);records=out/'rows';records.mkdir(exist_ok=True)
        if not (out/'START.json').exists():atomic_json(out/'START.json',{'prediction_lock_sha256':fh(run/'PREDICTION_LOCK.json'),'utc':utc()})
        need(read(out/'START.json')['prediction_lock_sha256']==fh(run/'PREDICTION_LOCK.json'),'eval parent mismatch')
        metrics=[];oldref=old_reference(args,rr);oldchecks=0;oldrows_checked=0
        for i,r in enumerate(rr):
            p=records/(rowid(r)+'.json');parent=run/'draws'/rowid(r);pred={};rec={}
            for g in GROUPS:
                q=read(parent/g/'RECEIPT.json');rec.update(q['methods'])
                with np.load(parent/g/'PREDICTIONS.npz',allow_pickle=False) as a:pred.update(dict(a))
            with np.load(parent/'python'/'OUTCOMES.npz',allow_pickle=False) as a:outcomes=dict(a)
            m={'row':r,'metrics':score(ev,outcomes,pred,rec,concordance_index_ipcw,Surv),'lock_entry':l['rows'][rowid(r)]}
            diag=read(parent/'python'/'RECEIPT.json')['metadata']['old_diagnostics']
            metadata_score(m['metrics'],rec,diag)
            if r['origin']=='LOCKED_06B':
                oldchecks+=compare_old_metric(m['metrics'],oldref[rowid(r)]);oldrows_checked+=1
            if p.exists():need(read(p)==m,'previous evaluation changed')
            else:atomic_json(p,m)
            metrics.append(m)
            if (i+1)%100==0:print('EVALUATED:',i+1,'/',len(rr),flush=True)
        need(oldrows_checked==4500 and oldchecks==36000,'incomplete 06B metric replay');cells,cons=summarize(ev,metrics,read(run/'BOOTSTRAP_PLAN.json'));mechanisms,failures=mechanism_summaries(metrics);dest=P(tempfile.mkdtemp(prefix='P6_06C_SIM_SCIENTIFIC_EVAL_',dir=run));atomic_json(dest/'CELLS.json',cells);atomic_json(dest/'CONTRASTS.json',cons)
        atomic_json(dest/'GATE_MECHANISMS.json',mechanisms);atomic_json(dest/'METHOD_STATUS_SUMMARY.json',failures)
        atomic_json(dest/'OLD_METRIC_REPLAY.json',{'status':'PASS_06B_REUSED_METRICS','rows':oldrows_checked,'method_values_checked':oldchecks,'old_evaluation_sha256':OLD_EVAL_SHA,'absolute_tolerance_uno':1e-12})
        atomic_json(dest/'SUMMARY.json',{'status':'PASS_06C_SIM_EVALUATION_COMPLETE','primary':next(c for c in cons if c['primary']),'secondary_descriptive_only':True,'n':len(metrics),'old_metric_replay_rows':oldrows_checked,'old_metric_values_checked':oldchecks,'prediction_lock_sha256':fh(run/'PREDICTION_LOCK.json')});
        with (dest/'REPLICATE_METRICS.jsonl').open('x') as h:
            for m in metrics:h.write(json.dumps(m,allow_nan=False)+'\n')
        for name in ('FREEZE.json','SEED_REGISTRY.tsv','BOOTSTRAP_PLAN.json','PREDICTION_LOCK.json'):shutil.copyfile(run/name,dest/name)
        review=j.support.package(dest);print('PASS_06C_SIM_EVALUATION_COMPLETE');print('REVIEW_ZIP:',review)

def analysis_fixtures(ev,official=None,Surv=None):
    # Artificial inputs only; never use a technical or scientific prediction in a metric fixture.
    checks=[];a=artificial_outcomes(10);p={k:-np.arange(500,dtype=float) for k in METHODS};p['M1_NEG']=-p['M1_POS'];rec={k:{'status':'VALID_TECHNICAL_FIT'} for k in METHODS};rec['M4_UTILITY_GATE'].update(action='M0',chosen='M0_TUNED_RIDGE',reason='ARTIFICIAL')
    m=score(ev,a,p,rec,official,Surv);need(m['support']=='PASS' and m['uno']['M0_TUNED_RIDGE']==1 and m['uno']['M1_NEG']==0,'artificial score');checks.append('perfect/tied-orientation fixture')
    m['uno'].update(M4_UTILITY_GATE=.65,M0_TUNED_RIDGE=.60,COXRTL_AUTHOR_IND=.70);m['statuses']['COXRTL_AUTHOR_IND']='RETURNED_UNCERTIFIED_DENSITY'
    mm=[]
    for i in range(250):
        q=json.loads(json.dumps(m));q['uno']['M4_UTILITY_GATE']=None if i==0 else .65;mm.append({'row':{'cell':'SIM06_005','replicate':str(i)},'metrics':q})
    boots=[dict(cell='SIM06_005',method='M4_UTILITY_GATE',reference='M0_TUNED_RIDGE',view='AS_RETURNED',seed=1550000123),dict(cell='SIM06_005',method='COXRTL_AUTHOR_IND',reference='M0_TUNED_RIDGE',view='AS_RETURNED',seed=1550000124),dict(cell='SIM06_005',method='COXRTL_AUTHOR_IND',reference='M0_TUNED_RIDGE',view='CERTIFIED_ONLY',seed=1550000125)]
    _,c=summarize(ev,mm,boots);need(c[0]['n_paired']==249 and abs(c[0]['mean']-.05)<1e-12 and c[0]['decision']=='POSITIVE','paired primary');checks.append('primary paired CI and missingness')
    need(c[1]['n_paired']==250 and c[2]['n_paired']==0,'author returned/certified separation');checks.append('certification subset')
    for q in mm[:20]:q['metrics']['uno']['M4_UTILITY_GATE']=None
    _,c=summarize(ev,mm,boots[:1]);need(c[0]['n_paired']==230 and c[0]['decision']=='INCONCLUSIVE_COMPLETENESS','primary completeness gate');checks.append('completeness threshold')
    return checks

def eval_fixtures(args):
    from sksurv.metrics import concordance_index_ipcw
    from sksurv.util import Surv
    ev=j.support.load(args.repo/'rework/P6_06B_SIM_EVAL_CONTRACT_r01.py','p6_06c_eval_fixtures')
    need(fh(args.repo/'rework/P6_06B_SIM_EVAL_CONTRACT_r01.py')==j.utility.DEPS['P6_06B_SIM_EVAL_CONTRACT_r01.py'],'eval code hash')
    counts=ev.metric_fixture_tests(True);need(counts=={'analytic':18,'reference':70,'registry_analysis':6},'reference fixture counts');print(json.dumps({'reference':counts,'new_analysis_fixtures':analysis_fixtures(ev,concordance_index_ipcw,Surv),'final_reporting_fixtures':extra_fixtures(ev)}));return 0

def main():
    ap=argparse.ArgumentParser(description=__doc__);g=ap.add_mutually_exclusive_group(required=True)
    for name in ('technical','eval-fixtures','freeze','fit','lock','evaluate'):g.add_argument('--'+name,action='store_true')
    ap.add_argument('--repo',type=P,default=HOME/'Documents/paper6_cross_species_osteosarcoma');ap.add_argument('--old-run',type=P,default=j.OLD_RUN);ap.add_argument('--eval-python',type=P,default=HOME/'.venvs/p6_06b_eval/bin/python');ap.add_argument('--out-root',type=P,default=ROOT);ap.add_argument('--archive-dir',type=P);ap.add_argument('--intake',type=P);ap.add_argument('--run',type=P);ap.add_argument('--phase',choices=('all','core','potl'),default='all');ap.add_argument('--tech-review',type=P);ap.add_argument('--tech-review-sha256');ap.add_argument('--approve');args=ap.parse_args()
    if args.technical:return technical(args)
    if args.eval_fixtures:return eval_fixtures(args)
    if args.freeze:freeze(args);return 0
    if args.fit:fit(args);return 0
    if args.lock:lock(args);return 0
    if args.evaluate:evaluate(args);return 0
    raise RuntimeError('unknown mode')
if __name__=='__main__':raise SystemExit(main())
