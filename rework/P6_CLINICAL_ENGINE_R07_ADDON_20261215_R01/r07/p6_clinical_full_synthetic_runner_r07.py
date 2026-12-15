#!/usr/bin/env python3
"""R07 synthetic-only runner with block-local inner-baseline reuse. No clinical input.
Every target-centred R05 world has 250 planned blocks; all observed single-source,
complete ensemble, and 20 null arms per source. Fit, verify, score are separate.
No real-data path, approval flag, security bypass, or modification of earlier runs.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
import argparse, fcntl, importlib.metadata as md, json, platform, shutil, sys, tempfile, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
import torch
import p6_clinical_core as c
import p6_clinical_candidate_workflow as w
import p6_clinical_prediction_lock_candidate as L
import p6_clinical_generalization_candidate as G
import p6_clinical_inner_source_candidate as I
import p6_clinical_eval_candidate as E
import p6_clinical_aggregate_candidate as A
import p6_clinical_synthetic_runner_r05 as S
import p6_clinical_inner_cache_r07 as C

HERE=Path(__file__).resolve().parent.parent
SCOPE='R07_SYNTHETIC_BLOCK_LOCAL_INNER_REUSE_CANDIDATE'
# Failure receipts only for enumerated model/numeric failures; contract/integrity
# HOLDs and unexpected exceptions STOP, not get relabelled as failed models.
KNOWN={'HOLD_RIDGE_SOLVER','HOLD_FOLD_VARIABILITY','HOLD_GENE_MOMENTS','HOLD_PATHWAY_MOMENTS','HOLD_COX_NONFINITE_ETA','HOLD_COX_NONFINITE_LIKELIHOOD','HOLD_CV_NONFINITE','HOLD_MLP_LOSS','HOLD_MLP_PARAMETERS','HOLD_MLP_PREDICTION','HOLD_SOURCE_SCORE_SCALE','HOLD_GATE_SCORE','HOLD_PREDICTION_NONFINITE','HOLD_SCALE_ROOT'}
POLICY={'min_pairs':10,'min_events':2,'calibration_min_events':10,'clinical_policy_approved':False,'synthetic_only':True,'budgets':list(c.BUDGETS),'repetitions':10,'folds':5,'null_per_source':20,'source_cv_folds':5,'inner_diagnostics_all_arms':True,'IBS':'PENDING_NOT_IMPLEMENTED','support_policy':'R05_ILLUSTRATIVE_NOT_CLINICAL_FREEZE','inner_baseline_reuse':'BLOCK_LOCAL_HASH_BOUND_R07'}

def fail_reason(exc):
    msg=str(exc); c.require(msg.split(':',1)[0] in KNOWN,'HOLD_UNCLASSIFIED_FAILURE:'+msg); return msg

def environment():
    return {'python':sys.version,'platform':platform.platform(),'machine':platform.machine(),'packages':sorted((d.metadata['Name'],d.version) for d in md.distributions() if d.metadata['Name']),'torch_threads':torch.get_num_threads(),'torch_interop_threads':torch.get_num_interop_threads(),'threads':{k:os.environ[k] for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}}

def code_binding():
    return {str(p.relative_to(HERE)):L.sha(p) for p in sorted(list(HERE.glob('*.py'))+list((HERE/'r07').glob('*.py'))) if not p.name.startswith('test_') and p.name!='verify_r07.py'}

def world(target,regime):
    desc=next(a for a in S.COUNTS if a[0]==target); beta,_=S.truth(target)
    src={a[0]:S.make_data(target,a,beta,'SOURCE') for a in S.COUNTS if a[1]==desc[1] and a[0]!=target}
    T,sp,mp,_,cs,clear,reg,_=S.world(target,regime,(src,{}, {},{}))
    return T,sp,mp,src,cs,clear,reg

def arms(src):
    names=tuple(sorted(src)); return [('SINGLE',(n,),None) for n in names]+[('ENSEMBLE',names,None)]+[('NULL',(n,),i) for n in names for i in range(1,21)]

def bid(row):return f"R{row['rep']:02d}_F{row['fold']:02d}_B{row['budget']:03d}"

def plan_for(T,src,reg,row,od):
    budget=list(row['training']) if reg['allocation_feasible_all_folds'][str(row['budget'])] else []
    return [dict(task_id=f"{bid(row)}_{arm}_{'_'.join(names)}_{nid or 0:02d}",target=T['cohort'].name,sources=list(names),arm=arm,null_id=nid,rep=row['rep'],fold=row['fold'],budget=row['budget'],test_ids=list(row['test']),pool_ids=list(row['pool']),budget_ids=budget,outcome_sha256=od) for arm,names,nid in arms(src)]

def source_seeds(target,name):
    return {'init':c.derived_seed(S.ROOT,target,name,'source-init'),'null':[c.derived_seed(S.ROOT,target,name,'null',i) for i in range(1,21)],'cv':c.derived_seed(S.ROOT,target,name,'R06_source_cv')}

def make_manifest(target,regime,W,env):
    T,sp,mp,src,cs,clear,reg=W; od=L.outcome_digest(S.outcomes(T)); rows=reg['rows']; c.require(len(rows)==250 and len({bid(r) for r in rows})==250,'HOLD_FULL_BLOCK_ROSTER')
    blocks={bid(r):{'plan_hash':c.json_hash(plan_for(T,src,reg,r,od)),'tasks':len(arms(src)),'allocation':reg['allocation_feasible_all_folds'][str(r['budget'])]} for r in rows}
    return dict(scope=SCOPE,target=target,regime=regime,policy=POLICY,code=code_binding(),fit_environment=env,environment_sha256=c.json_hash(env),target_hash=T['hash'],target_outcome_sha256=od,source_hashes={n:d['hash'] for n,d in src.items()},source_outcome_hashes={n:L.outcome_digest(S.outcomes(d)) for n,d in src.items()},registry_sha256=reg['sha256'],spec_sha256=sp.sha256,mapping_sha256=mp,source_seeds={n:source_seeds(target,n) for n in sorted(src)},blocks=blocks,planned_blocks=250,planned_tasks=sum(b['tasks'] for b in blocks.values()),clinical_authorization=False)

def write_or_match(p,obj):
    if p.exists(): c.require(c.json_hash(L.read(p))==c.json_hash(obj),'HOLD_EXISTING_RECEIPT_CHANGED:'+p.name)
    else:L.write_new(p,obj)

def atomic_dir(parent,name,fn):
    dest=parent/name; c.require(not dest.exists(),'HOLD_CHECKPOINT_ALREADY_EXISTS')
    tmp=Path(tempfile.mkdtemp(prefix='.pending_'+name+'_',dir=parent))
    # If interrupted, preserve unfinished directory for forensic review. Never count it.
    fn(tmp); c.require(not dest.exists(),'HOLD_CHECKPOINT_RACE'); os.rename(tmp,dest)
    fd=os.open(parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return dest

def fit_bank(root,F,W):
    T,sp,mp,src,cs,clear,reg=W; target=T['cohort'].name; models={}; model_receipts={}; source_cv={}
    for n,d in sorted(src.items()):
        seeds=F['source_seeds'][n]; x,t,e=d['x'],d['t'],d['e']; names=d['ids']
        for i in range(21):
            key=f'{n}_{i:02d}'
            try:
                fit=w.fit_bound_source(d['cohort'],x,t,e,names,sp.genes,sp,mp,seeds['init']) if i==0 else w.fit_bound_null_source(d['cohort'],x,t,e,names,sp.genes,sp,mp,seeds['init'],['SYN']*len(names),seeds['null'],i)
                models[n,i]=fit; model_receipts[key]=dict(status='FITTED',fit_sha256=fit.fitted_hash,cohort_sha256=fit.cohort_hash,null_receipt_sha256=fit.null_receipt_sha256,training_diagnostics=fit.fitted.training_diagnostics,transform=fit.fitted.transform.report())
            except c.Hold as ex:
                why=fail_reason(ex); model_receipts[key]=dict(status='UNAVAILABLE',reason=why)
        if (n,0) in models:
            p=I.source_plan(d['cohort'],names,e,seeds['cv']); source_cv[n]={'plan':p,'expected_plan_sha':c.json_hash(p),'expected_parent_sha':models[n,0].fitted_hash,'expected_cohort_sha':models[n,0].cohort_hash}
        else: source_cv[n]={'status':'UNAVAILABLE','reason':model_receipts[n+'_00']['reason']}
    # Refit deterministically on resume; no untrusted pickle/model objects are loaded.
    bank=root/'SOURCE_BANK'
    base={'scope':SCOPE,'freeze_sha256':L.sha(root/'FREEZE.json'),'models':model_receipts,'source_cv':source_cv,'null_models_per_source':20,'scientific_metrics_computed':False}
    def build(d):
        dig={}
        for n,v in source_cv.items():
            if 'plan' not in v:continue
            dat=src[n]; q=I.capture_source(dat['cohort'],models[n,0],dat['x'],dat['t'],dat['e'],dat['ids'],sp.genes,v['plan'],v['expected_plan_sha']); path=d/(n+'_CV.json'); dig[n]=I.publish_source(path,q,**{k:v[k] for k in ('expected_plan_sha','expected_parent_sha','expected_cohort_sha')})
        L.write_new(d/'BANK.json',dict(base,cv_receipts=dig))
    if not bank.exists():atomic_dir(root,'SOURCE_BANK',build)
    old=verify_bank(root,F,W)
    c.require(c.json_hash({k:v for k,v in old.items() if k!='cv_receipts'})==c.json_hash(base),'HOLD_SOURCE_BANK_REPLAY_DRIFT')
    return models,old

def verify_bank(root,F,W):
    _,_,_,src,_,_,_=W; d=root/'SOURCE_BANK'; a=L.read(d/'BANK.json'); c.require(a['scope']==SCOPE and a['freeze_sha256']==L.sha(root/'FREEZE.json') and a['scientific_metrics_computed'] is False,'HOLD_BANK_PARENT')
    c.require(set(a['models'])=={f'{n}_{i:02d}' for n in src for i in range(21)} and set(a['source_cv'])==set(src),'HOLD_SOURCE_BANK_ROSTER')
    expect=set()
    for n,s in a['source_cv'].items():
        observed=a['models'][n+'_00']; dat=src[n]
        if observed['status']=='FITTED':
            expect.add(n);p=I.source_plan(dat['cohort'],dat['ids'],dat['e'],F['source_seeds'][n]['cv']);c.require(c.json_hash(p)==s['expected_plan_sha']==c.json_hash(s['plan']) and s['expected_parent_sha']==observed['fit_sha256'] and s['expected_cohort_sha']==c.cohort_binding(dat['cohort']),'HOLD_SOURCE_CV_PLAN'); path=d/(n+'_CV.json');c.require(L.sha(path)==a['cv_receipts'][n],'HOLD_SOURCE_CV_CHANGED'); q=I.validate_source_receipt(L.read(path),s['expected_plan_sha'],s['expected_parent_sha'],s['expected_cohort_sha']);c.require(q['outcome_sha256']==F['source_outcome_hashes'][n],'HOLD_SOURCE_CV_OUTCOME')
        else:c.require(observed['status']=='UNAVAILABLE' and s['status']=='UNAVAILABLE' and s['reason']==observed['reason'],'HOLD_SOURCE_CV_FAILURE')
        for i in range(21):
            r=a['models'][f'{n}_{i:02d}'];c.require(r['status'] in ('FITTED','UNAVAILABLE'),'HOLD_SOURCE_BANK_STATUS')
            if r['status']=='FITTED': c.require(L.valid_hash(r['fit_sha256']) and r['cohort_sha256']==c.cohort_binding(dat['cohort']) and (i==0 and r['null_receipt_sha256'] is None or i>0 and L.valid_hash(r['null_receipt_sha256'])),'HOLD_SOURCE_MODEL_BINDING')
            else:c.require(isinstance(r['reason'],str) and r['reason'].split(':',1)[0] in KNOWN,'HOLD_SOURCE_FAILURE_REASON')
    c.require(set(a['cv_receipts'])==expect and {p.name for p in d.iterdir()}=={'BANK.json'}|{n+'_CV.json' for n in expect},'HOLD_SOURCE_CV_FILE_ROSTER');return a

def block_fit(root,F,W,row,models,bank):
    T,sp,mp,src,cs,clear,reg=W; target=T['cohort'].name; plans=plan_for(T,src,reg,row,F['target_outcome_sha256']); b=row['budget']; names=plans[0]['budget_ids']; test=plans[0]['test_ids']; st=time.perf_counter(); base=None; bp={}; why=None; meta={}; records=[]; gd=[]; inn=[]; prepared=None
    if names:
        x,t,e=S.take(T,names); xt=T['x'][[T['index'][n] for n in test]]
        try:
            base=w.fit_bound_baseline(T['cohort'],reg,row['rep'],row['fold'],b,x,t,e,names,sp.genes,sp,mp); bp={k:v.tolist() for k,v in base.fitted.predict(xt,sp.genes).items()};meta={'fit_sha256':base.fitted_hash,'lambda':base.fitted.lam,'cv_scores':base.fitted.cv_scores,'inner_diagnostics':base.fitted.inner_diagnostics,'final_diagnostics':base.fitted.final_diagnostics,'transform':base.fitted.transform.report()}
        except c.Hold as ex:why=fail_reason(ex)
    else:why='HOLD_ALLOCATION_ALL_FOLDS'
    for task in plans:
        decision=None; p=dict(bp); gate=None; err=why; arm=task['arm']; sn=task['sources']; i=task['null_id'] or 0; h=base.fitted_hash if base else c.json_hash({'task':task['task_id'],'failure':err})
        if base:
            missing=[f'{n}_{i:02d}' for n in sn if (n,i) not in models]
            if missing:err='HOLD_REQUIRED_SOURCE_UNAVAILABLE:'+','.join(missing)
            else:
                try:
                    z=w.fit_bound_transfer(cs,clear,target,base,[models[n,i] for n in sn],'EQUAL_ENSEMBLE' if arm=='ENSEMBLE' else 'SINGLE',x,t,e,names,sp.genes,null_control=arm=='NULL'); p={k:v.tolist() for k,v in z.predict(xt,sp.genes).items()};gate=z.gate;h=z.sha256;decision=z
                except c.Hold as ex:err=fail_reason(ex)
        r=dict(task_id=task['task_id'],test_ids=test,fit_sha256=h,predictions=p,gate=gate,unavailable={m:err or 'HOLD_MISSING' for m in L.METHODS if m not in p});L.validate_record(r,task);records.append(r)
        if decision is None:
            gd.append(G.unavailable_diagnostic(task,r,err));inn.append(I.unavailable_inner(task,r,err))
        else:
            try:gd.append(G.capture_diagnostic(task,r,decision,x,t,e,names,sp.genes,xt,test))
            except c.Hold as ex:gd.append(G.unavailable_diagnostic(task,r,fail_reason(ex)))
            try:
                if prepared is None:prepared=C.prepare(task,base.fitted,T['cohort'],reg,x,t,e,names,sp.genes)
                inn.append(C.capture(task,r,decision,prepared))
            except c.Hold as ex:inn.append(I.unavailable_inner(task,r,fail_reason(ex)))
    def build(d):
        d0=d/'locked'; fr=L.sha(root/'FREEZE.json'); env=F['environment_sha256']; ph=L.publish_lock(d0,plans,records,freeze_sha256=fr,fit_environment_sha256=env);bind={'expected_freeze_sha256':fr,'expected_fit_environment_sha256':env,'expected_plan_sha256':L.sha(d0/'TASK_PLAN.json')}; dg=G.publish_diagnostics(d/'GENERALIZATION.json',d0,ph,gd,**bind); di=I.publish_inner(d/'INNER.json',d0,ph,inn,**bind)
        L.write_new(d/'BLOCK.json',dict(scope=SCOPE,block=bid(row),plan_hash=c.json_hash(plans),source_bank_sha256=L.sha(root/'SOURCE_BANK/BANK.json'),prediction_lock_sha256=ph,bindings=bind,generalization_sha256=dg,inner_sha256=di,baseline=meta,baseline_failure=why,planned=len(plans),complete_predictions=sum(len(r['predictions'])==6 for r in records),generalization_captured=sum(r['status']=='CAPTURED' for r in gd),inner_captured=sum(r['status']=='CAPTURED' for r in inn),elapsed_seconds=time.perf_counter()-st,scientific_metrics_computed=False))
    return atomic_dir(root/'blocks',bid(row),build)

def verify_block(root,F,W,row):
    T,sp,mp,src,cs,clear,reg=W; d=root/'blocks'/bid(row); a=L.read(d/'BLOCK.json'); plan=plan_for(T,src,reg,row,F['target_outcome_sha256']); fr=L.sha(root/'FREEZE.json');bind={'expected_freeze_sha256':fr,'expected_fit_environment_sha256':F['environment_sha256'],'expected_plan_sha256':L.sha(d/'locked/TASK_PLAN.json')};c.require({p.name for p in d.iterdir()}=={'BLOCK.json','locked','GENERALIZATION.json','INNER.json'},'HOLD_BLOCK_FILE_ROSTER');c.require(a['scope']==SCOPE and a['block']==bid(row) and a['scientific_metrics_computed'] is False and a['source_bank_sha256']==L.sha(root/'SOURCE_BANK/BANK.json') and a['bindings']==bind,'HOLD_BLOCK_BINDING');c.require(a['plan_hash']==F['blocks'][bid(row)]['plan_hash']==c.json_hash(plan)==c.json_hash(L.read(d/'locked/TASK_PLAN.json')),'HOLD_BLOCK_PLAN');ph=a['prediction_lock_sha256']; pp,rr=G._parents(d/'locked',ph,bind)
    c.require(a['planned']==len(pp) and a['complete_predictions']==sum(len(r['predictions'])==6 for r in rr.values()),'HOLD_BLOCK_COUNTS');bank=L.read(root/'SOURCE_BANK/BANK.json')
    for k,t in pp.items():
        g=rr[k]['gate']; i=t['null_id'] or 0
        if g is not None:
            c.require(g.get('bound_sources')==t['sources'] and g.get('arm')==('EQUAL_ENSEMBLE' if t['arm']=='ENSEMBLE' else 'SINGLE') and g.get('seed')==row['gate_seed'] and g.get('null_id')==t['null_id'] and g.get('null_control') is (t['arm']=='NULL'),'HOLD_BLOCK_GATE_BINDING')
            if i:c.require(g['null_receipt_sha256']==bank['models'][f"{t['sources'][0]}_{i:02d}"]['null_receipt_sha256'],'HOLD_BLOCK_NULL_BINDING')
    for name,key,scope in [('GENERALIZATION.json','generalization_sha256','CANDIDATE_DIAGNOSTIC_PREDICTIONS_ONLY'),('INNER.json','inner_sha256','R04_INNER_DIAGNOSTIC_PREDICTIONS_ONLY')]:
        p=d/name;c.require(L.sha(p)==a[key],'HOLD_BLOCK_DIAGNOSTIC_HASH');v=L.read(p);c.require(v['scope']==scope and v['parent_lock_sha256']==ph and v['bindings']==bind and v['scientific_metrics_computed'] is False,'HOLD_BLOCK_DIAGNOSTIC_PARENT'); by={r['task_id']:r for r in v['records']};c.require(len(by)==len(v['records']) and set(by)==set(pp),'HOLD_BLOCK_DIAGNOSTIC_ROSTER')
        if name.startswith('GENERALIZATION'):G._validate_all(pp,rr,v['records']); count=a['generalization_captured']
        else:
            for k,z in by.items():I.validate_inner(pp[k],rr[k],z)
            count=a['inner_captured']
        c.require(count==sum(z['status']=='CAPTURED' for z in by.values()),'HOLD_BLOCK_DIAGNOSTIC_COUNTS')
    return a

def complete_roster(expected,actual):
    c.require(not set(actual)-set(expected),'HOLD_UNPLANNED_BLOCK');return set(actual)==set(expected)

def verify_all(root,F,W):
    verify_bank(root,F,W); rows=W[-1]['rows']; dirs={p.name for p in (root/'blocks').iterdir() if not p.name.startswith('.pending_')}; full=complete_roster(F['blocks'],dirs); receipts={}
    for r in rows:
        k=bid(r)
        if k in dirs:receipts[k]=verify_block(root,F,W,r)
    return full,receipts

def make_master(root,F,receipts):
    c.require(complete_roster(F['blocks'],receipts),'HOLD_INCOMPLETE_MASTER_ROSTER');return dict(scope=SCOPE,freeze_sha256=L.sha(root/'FREEZE.json'),source_bank_sha256=L.sha(root/'SOURCE_BANK/BANK.json'),blocks={k:L.sha(root/'blocks'/k/'BLOCK.json') for k in sorted(receipts)},planned_tasks=F['planned_tasks'],prediction_tasks=sum(a['planned'] for a in receipts.values()),scientific_metrics_computed=False,clinical_authorization=False)

def fit(root,F,W,max_new):
    models,bank=fit_bank(root,F,W);full,old=verify_all(root,F,W);count=0
    for r in W[-1]['rows']:
        k=bid(r)
        if k in old:continue
        if max_new is not None and count>=max_new:break
        block_fit(root,F,W,r,models,bank);a=verify_block(root,F,W,r);old[k]=a;count+=1;print('BLOCK',k,a['complete_predictions'],'/',a['planned'],flush=True)
    if complete_roster(F['blocks'],old):
        master=make_master(root,F,old);write_or_match(root/'MASTER_PREDICTION_LOCK.json',master);print('MASTER_LOCK_SHA256',L.sha(root/'MASTER_PREDICTION_LOCK.json'),flush=True)
    print('STATUS', 'COMPLETE_PREDICTIONS_ONLY' if len(old)==250 else 'PARTIAL_PREDICTIONS_ONLY',len(old),'/',250,'NEW',count,flush=True)

def evaluate(root,F,W,expected_lock):
    # All 250 blocks, not merely a successful subset, must be fixed BEFORE scoring.
    full,receipts=verify_all(root,F,W);c.require(full,'HOLD_INCOMPLETE_MASTER_ROSTER'); p=root/'MASTER_PREDICTION_LOCK.json';c.require(L.valid_hash(expected_lock) and L.sha(p)==expected_lock and c.json_hash(L.read(p))==c.json_hash(make_master(root,F,receipts)),'HOLD_MASTER_LOCK_BINDING');E.official_api();T,sp,mp,src,cs,clear,reg=W; om={T['cohort'].name:S.outcomes(T)}; all_rows=[]; evalenv=environment(); evroot=root/'evaluation';evroot.mkdir(exist_ok=False); L.write_new(evroot/'EVAL_BINDING.json',dict(master_sha256=expected_lock,environment=evalenv,policy=POLICY))
    for k,a in receipts.items():
        d=root/'blocks'/k; locked=d/'locked'; ph=a['prediction_lock_sha256'];bind=a['bindings']; common=dict(outcomes_by_target=om,min_pairs=POLICY['min_pairs'],min_events=POLICY['min_events'],**bind); metrics=E.evaluate_locked_batch(locked,ph,calibration_min_events=POLICY['calibration_min_events'],**common);gen=G.evaluate_diagnostics(d/'GENERALIZATION.json',a['generalization_sha256'],locked,ph,calibration_min_events=POLICY['calibration_min_events'],**common);inner=I.evaluate_inner(d/'INNER.json',a['inner_sha256'],locked,ph,**common);st=I.stability_from_locked_inner(d/'INNER.json',a['inner_sha256'],locked,ph,**bind);L.write_new(evroot/(k+'.json'),dict(metrics=metrics,generalization=gen,inner=inner,stability=st,master_sha256=expected_lock));all_rows.extend(metrics)
    source_result={}; bank=L.read(root/'SOURCE_BANK/BANK.json')
    for n,s in bank['source_cv'].items():
        if 'plan' not in s:source_result[n]=s;continue
        source_result[n]=I.evaluate_source(root/'SOURCE_BANK'/(n+'_CV.json'),bank['cv_receipts'][n],**{k:s[k] for k in ('expected_plan_sha','expected_parent_sha','expected_cohort_sha')},outcomes_by_id=S.outcomes(src[n]),min_pairs=POLICY['min_pairs'],min_events=POLICY['min_events'])
    groups={}
    for r in all_rows:groups.setdefault((r['arm'],tuple(r['sources']),r['null_id']),[]).append(r)
    summaries=[]
    for (arm,names,nid),v in groups.items():
        for scheme in ('PRIMARY_POOL','SENS_FULL_COHORT','SENS_BUDGET'):
            for lo,hi in [(10,40),(10,20),(20,40),(40,80),(80,150)]:summaries.append(dict(arm=arm,sources=names,null_id=nid,scheme=scheme,low=lo,high=hi,contrast=A.aggregate_pair(v,lo,hi,scheme)))
    single={s['sources'][0]:s['contrast'] for s in summaries if s['arm']=='SINGLE' and s['scheme']=='PRIMARY_POOL' and (s['low'],s['high'])==(10,40)}
    L.write_new(evroot/'SUMMARY.json',dict(scope=SCOPE,master_sha256=expected_lock,source=source_result,pair_summaries=summaries,strict_target=A.strict_target_summary(single,sorted(src)),p4=A.p4_baseline_once(all_rows),clinical_authorization=False,IBS='PENDING',files={p.name:L.sha(p) for p in evroot.glob('*.json')}))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--target',required=True,choices=[a[0] for a in S.COUNTS]);p.add_argument('--regime',required=True,choices=S.REGIMES);p.add_argument('--output',required=True,type=Path);p.add_argument('--phase',choices=['fit','verify','evaluate'],default='fit');p.add_argument('--max-new-blocks',type=int);p.add_argument('--expected-lock-sha256');a=p.parse_args();c.require(a.max_new_blocks is None or a.phase=='fit' and a.max_new_blocks>=1,'HOLD_MAX_BLOCKS');torch.set_num_threads(1);torch.set_num_interop_threads(1);root=a.output.resolve(); W=world(a.target,a.regime);env=environment()
    if not root.exists():
        c.require(a.phase=='fit','HOLD_NO_RUN');root.mkdir(parents=True,exist_ok=False);(root/'blocks').mkdir();L.write_new(root/'FREEZE.json',make_manifest(a.target,a.regime,W,env))
    with (root/'.RUN_MUTEX').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB); F=L.read(root/'FREEZE.json');c.require(c.json_hash(F)==c.json_hash(make_manifest(a.target,a.regime,W,F['fit_environment'])),'HOLD_RUN_FREEZE_CHANGED')
        if a.phase=='fit':
            c.require(c.json_hash(env)==F['environment_sha256'],'HOLD_FIT_ENVIRONMENT_CHANGED');fit(root,F,W,a.max_new_blocks)
        elif a.phase=='verify':
            full,r=verify_all(root,F,W);print('VERIFIED',len(r),'/',250,'TASKS',sum(x['planned'] for x in r.values()),'COMPLETE',full,flush=True)
            if full:c.require(c.json_hash(L.read(root/'MASTER_PREDICTION_LOCK.json'))==c.json_hash(make_master(root,F,r)),'HOLD_MASTER_LOCK_BINDING')
        else:evaluate(root,F,W,a.expected_lock_sha256)
if __name__=='__main__':main()
