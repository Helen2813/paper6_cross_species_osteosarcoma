#!/usr/bin/env python3
"""R09 synthetic-only, resumable evaluation of complete R07 and R08 prediction locks.
No fits, no clinical-data input, no alternative metric backend, no parent writes.
A partial evaluation is not a scientific summary; completed checkpoints are immutable.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import argparse, fcntl, math, re, sys, tempfile
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict
from statistics import mean
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'r07'),str(ROOT/'r08')]
import torch
import p6_clinical_core as c
import p6_clinical_full_synthetic_runner_r07 as R
import p6_clinical_probability_runner_r08 as R8
import p6_clinical_probability_r08 as P
import p6_clinical_eval_candidate as E
import p6_clinical_generalization_candidate as G
import p6_clinical_inner_source_candidate as I
import p6_clinical_prediction_lock_candidate as L
import p6_clinical_aggregate_candidate as A
import p6_clinical_synthetic_runner_r05 as S

SCOPE='R09_SYNTHETIC_RESUMABLE_EVALUATION_CANDIDATE'
SCHEMES=('PRIMARY_POOL','SENS_FULL_COHORT','SENS_BUDGET')
CONTRASTS=((10,40),(10,20),(20,40),(40,80),(80,150))
POLICY={'rank':R.POLICY,'probability':P.POLICY,'contrasts':[list(x) for x in CONTRASTS],
        'ibs_summary':'DESCRIPTIVE_PAIRED_AVAILABLE_WITH_DENOMINATORS_NO_SELECTION',
        'partial_aggregation':False,'reference_required':'scikit-survival 0.23.1',
        'clinical_authorization':False,'source_selection_permitted':False}

def need(ok,why): c.require(ok,why)
def same(a,b): return c.json_hash(a)==c.json_hash(b)
def file_ok(p): return p.is_file() and not p.is_symlink()
def read(p):
    need(file_ok(p),'HOLD_R09_MISSING_OR_UNSAFE_FILE:'+p.name);return L.read(p)
def fsync_dir(p):
    fd=os.open(p,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def publish(p,obj):
    # L.write_new uses a fully written, fsynced temporary file + no-replace link.
    L.write_new(p,obj);fsync_dir(p.parent)
def code_binding():
    files={**R.code_binding(),**{str(p.relative_to(ROOT)):L.sha(p) for p in sorted((ROOT/'r08').glob('p6_*.py'))},str(Path(__file__).relative_to(ROOT)):L.sha(Path(__file__))}
    return files

def distinct_paths(*paths):
    for i,p in enumerate(paths):
        for q in paths[i+1:]:need(p!=q and p not in q.parents and q not in p.parents,'HOLD_R09_SEPARATE_ROOTS')

@dataclass
class Context:
    parent: Path
    probability: Path
    f: dict
    world: tuple
    receipts: dict
    bank: dict
    binding: dict
    plans: dict


def load_context(parent,prob,rank_sha,prob_sha):
    """Fail closed BEFORE creating an evaluation directory or opening a metric API."""
    distinct_paths(parent,prob)
    need(L.valid_hash(rank_sha) and L.valid_hash(prob_sha),'HOLD_R09_EXTERNAL_MASTER_DIGESTS_REQUIRED')
    f,w=R8.parent(parent);full,receipts=R.verify_all(parent,f,w)
    need(full and set(receipts)==set(f['blocks']),'HOLD_R09_INCOMPLETE_RANK_MASTER')
    rp=parent/'MASTER_PREDICTION_LOCK.json';pm=prob/'MASTER_PROBABILITY_LOCK.json'
    need(file_ok(rp) and L.sha(rp)==rank_sha and same(read(rp),R.make_master(parent,f,receipts)),'HOLD_R09_RANK_MASTER')
    # R08 requires same capture environment; any migration is a separate reviewed step.
    need(same(read(prob/'BINDING.json'),R8.binding(parent,f,w)),'HOLD_R09_PROBABILITY_BINDING')
    need((prob/'blocks').is_dir() and not (prob/'blocks').is_symlink(),'HOLD_R09_PROBABILITY_DIRECTORY')
    files={p.stem:p for p in (prob/'blocks').iterdir() if p.suffix=='.json' and not p.name.startswith('.pending_')}
    need(set(files)==set(receipts) and all(file_ok(p) for p in files.values()),'HOLD_R09_INCOMPLETE_PROBABILITY_ROSTER')
    need(file_ok(pm) and L.sha(pm)==prob_sha and same(read(pm),R8.master(prob,parent,f,receipts)) and read(pm)['parent_master_sha256']==rank_sha,'HOLD_R09_PROBABILITY_MASTER')
    plans={};prob_master=read(pm)
    for k,a in sorted(receipts.items()):
        q=read(files[k]);need(L.sha(files[k])==prob_master['blocks'][k],'HOLD_R09_PROBABILITY_HASH')
        R8.validate_block(parent,w,k,a,q)
        plan=L.validate_plan(read(parent/'blocks'/k/'locked/TASK_PLAN.json'))
        need(set(plan)==set(q['records']),'HOLD_R09_TASK_ROSTER')
        plans[k]=plan
    bank=R.verify_bank(parent,f,w);slots={}
    for k,a in sorted(receipts.items()):
        slots['block_'+k]={'kind':'BLOCK','block':k,'block_sha256':L.sha(parent/'blocks'/k/'BLOCK.json'),'probability_sha256':L.sha(files[k]),'task_ids':sorted(plans[k])}
    for n,s in sorted(bank['source_cv'].items()):
        need(re.fullmatch(r'[A-Za-z0-9_-]+',n) is not None,'HOLD_R09_SOURCE_NAME')
        slots['source_'+n]={'kind':'SOURCE','source':n,'cv_sha256':bank['cv_receipts'].get(n),'plan_sha256':c.json_hash(s)}
    binding=dict(scope=SCOPE,clinical_authorization=False,rank_master_sha256=rank_sha,probability_master_sha256=prob_sha,
                 freeze_sha256=L.sha(parent/'FREEZE.json'),source_bank_sha256=L.sha(parent/'SOURCE_BANK/BANK.json'),
                 probability_binding_sha256=L.sha(prob/'BINDING.json'),environment=R.environment(),code=code_binding(),policy=POLICY,slots=slots)
    return Context(parent,prob,f,w,receipts,bank,binding,plans)


def metric_identity(r,t):
    return all(r.get(k)==t[k] for k in ('task_id','target','sources','arm','null_id','rep','fold','budget'))

def check_number(x,lo=None,hi=None):
    need(x is None or type(x) in (float,int) and math.isfinite(x) and (lo is None or x>=lo) and (hi is None or x<=hi),'HOLD_R09_INVALID_METRIC')

def check_block_result(result,plan):
    need(set(result)=={'metrics','generalization','inner','stability','probability'},'HOLD_R09_BLOCK_RESULT_SCHEMA')
    for key in ('metrics','generalization','inner','probability'):
        rows=result[key];need(isinstance(rows,list) and len(rows)==len(plan),'HOLD_R09_RESULT_TASK_COUNT:'+key)
        by={r['task_id']:r for r in rows};need(set(by)==set(plan) and len(by)==len(rows),'HOLD_R09_RESULT_TASK_ROSTER:'+key)
        for tid,t in plan.items():need(metric_identity(by[tid],t),'HOLD_R09_RESULT_TASK_IDENTITY:'+key)
    for r in result['metrics']:
        need(set(r['weights'])==set(SCHEMES),'HOLD_R09_RANK_SCHEME')
        for w in r['weights'].values():
            need(set(w['uno'])==set(L.METHODS),'HOLD_R09_RANK_METHODS')
            for v in w['uno'].values():check_number(v,0,1)
    for r in result['probability']:
        need(set(r['weights'])==set(SCHEMES),'HOLD_R09_IBS_SCHEME')
        for w in r['weights'].values():
            need(set(w)==set(L.METHODS),'HOLD_R09_IBS_METHODS')
            for v in w.values():
                need(v['status'] in ('NOT_EVALUABLE','EVALUABLE_REFERENCE_VERIFIED'),'HOLD_R09_UNVERIFIED_BRIER')
                if v['status']=='EVALUABLE_REFERENCE_VERIFIED':
                    need(v.get('ibs') is not None and v.get('reference_version')=='0.23.1','HOLD_R09_MISSING_IBS_OR_REFERENCE');check_number(v['ibs'],0)
                    grid=v.get('grid');brier=v.get('brier');need(isinstance(grid,list) and isinstance(brier,list) and len(grid)==len(brier)>=2 and all(type(x) in (int,float) and math.isfinite(x) for x in grid) and all(a<b for a,b in zip(grid,grid[1:])),'HOLD_R09_IBS_GRID')
                    for x in brier:need(x is not None,'HOLD_R09_MISSING_BRIER');check_number(x,0)
                else:need(isinstance(v.get('reason'),str) and v.get('ibs') is None,'HOLD_R09_IBS_UNAVAILABLE_REASON')
    need(isinstance(result['stability'],list),'HOLD_R09_STABILITY_SCHEMA')


def compute_slot(ctx,key):
    s=ctx.binding['slots'][key];root=ctx.parent;prob=ctx.probability;w=ctx.world;f=ctx.f;T,_,_,src,_,_,reg=w
    need(L.sha(root/'MASTER_PREDICTION_LOCK.json')==ctx.binding['rank_master_sha256'] and L.sha(prob/'MASTER_PROBABILITY_LOCK.json')==ctx.binding['probability_master_sha256'],'HOLD_R09_PARENT_CHANGED')
    need(L.sha(root/'FREEZE.json')==ctx.binding['freeze_sha256'] and L.sha(root/'SOURCE_BANK/BANK.json')==ctx.binding['source_bank_sha256'] and L.sha(prob/'BINDING.json')==ctx.binding['probability_binding_sha256'],'HOLD_R09_INPUT_BINDING_CHANGED')
    if s['kind']=='SOURCE':
        n=s['source'];cv=ctx.bank['source_cv'][n]
        if 'plan' not in cv:return {'source':n,'status':'UNAVAILABLE','reason':cv['reason']}
        p=root/'SOURCE_BANK'/(n+'_CV.json');need(L.sha(p)==s['cv_sha256'],'HOLD_R09_SOURCE_CHANGED')
        result=I.evaluate_source(p,s['cv_sha256'],**{k:cv[k] for k in ('expected_plan_sha','expected_parent_sha','expected_cohort_sha')},outcomes_by_id=S.outcomes(src[n]),min_pairs=R.POLICY['min_pairs'],min_events=R.POLICY['min_events'])
        need(L.sha(p)==s['cv_sha256'],'HOLD_R09_SOURCE_CHANGED');return {'source':n,'status':'EVALUATED','metrics':result}
    k=s['block'];a=ctx.receipts[k];d=root/'blocks'/k;locked=d/'locked';p=prob/'blocks'/(k+'.json');row=next(r for r in reg['rows'] if R.bid(r)==k)
    need(L.sha(d/'BLOCK.json')==s['block_sha256'] and L.sha(p)==s['probability_sha256'],'HOLD_R09_BLOCK_CHANGED')
    need(same(R.verify_block(root,f,w,row),a),'HOLD_R09_BLOCK_CHANGED')
    q=R8.validate_block(root,w,k,a,read(p));ph=a['prediction_lock_sha256'];bind=a['bindings'];common=dict(outcomes_by_target={T['cohort'].name:S.outcomes(T)},min_pairs=R.POLICY['min_pairs'],min_events=R.POLICY['min_events'],**bind)
    metrics=E.evaluate_locked_batch(locked,ph,calibration_min_events=R.POLICY['calibration_min_events'],**common)
    gen=G.evaluate_diagnostics(d/'GENERALIZATION.json',a['generalization_sha256'],locked,ph,calibration_min_events=R.POLICY['calibration_min_events'],**common)
    inner=I.evaluate_inner(d/'INNER.json',a['inner_sha256'],locked,ph,**common)
    stability=I.stability_from_locked_inner(d/'INNER.json',a['inner_sha256'],locked,ph,**bind)
    curves=R8.evaluate_block(root,w,k,a,q)
    result=dict(metrics=metrics,generalization=gen,inner=inner,stability=stability,probability=curves)
    check_block_result(result,ctx.plans[k]);need(L.sha(d/'BLOCK.json')==s['block_sha256'] and L.sha(p)==s['probability_sha256'] and same(R.verify_block(root,f,w,row),a),'HOLD_R09_BLOCK_CHANGED_DURING_EVALUATION');return result


def validate_result(ctx,key,result):
    s=ctx.binding['slots'][key]
    if s['kind']=='BLOCK':check_block_result(result,ctx.plans[s['block']]);return
    need(result.get('source')==s['source'] and result.get('status') in ('EVALUATED','UNAVAILABLE'),'HOLD_R09_SOURCE_RESULT')
    if s['cv_sha256'] is None:need(result['status']=='UNAVAILABLE' and isinstance(result.get('reason'),str),'HOLD_R09_SOURCE_MISSING')
    else:need(result['status']=='EVALUATED' and result['metrics']['cohort']==s['source'] and result['metrics']['planned_folds']==5 and result['metrics']['source_selection_permitted'] is False,'HOLD_R09_SOURCE_RESULT')


def validate_checkpoint(out,binding,key,validator):
    d=out/'checkpoints'/key;need(d.is_dir() and not d.is_symlink(),'HOLD_R09_CHECKPOINT_DIRECTORY')
    need({p.name for p in d.iterdir()}=={'RESULT.json','RECEIPT.json'},'HOLD_R09_CHECKPOINT_FILES')
    r=read(d/'RECEIPT.json');p=d/'RESULT.json';expected=dict(scope=SCOPE,binding_sha256=L.sha(out/'EVAL_BINDING.json'),slot=key,slot_binding_sha256=c.json_hash(binding['slots'][key]),result_sha256=L.sha(p),clinical_authorization=False)
    need(same(r,expected),'HOLD_R09_CHECKPOINT_DIGEST:'+key)
    result=read(p);validator(key,result);return r,result


def write_checkpoint(out,binding,key,result,validator):
    validator(key,result)
    def build(d):
        publish(d/'RESULT.json',result);publish(d/'RECEIPT.json',dict(scope=SCOPE,binding_sha256=L.sha(out/'EVAL_BINDING.json'),slot=key,slot_binding_sha256=c.json_hash(binding['slots'][key]),result_sha256=L.sha(d/'RESULT.json'),clinical_authorization=False));fsync_dir(d)
    R.atomic_dir(out/'checkpoints',key,build)
    return validate_checkpoint(out,binding,key,validator)


def checkpoint_roster(out,binding,validator):
    d=out/'checkpoints';need(d.is_dir() and not d.is_symlink(),'HOLD_R09_CHECKPOINT_ROOT')
    actual={p.name for p in d.iterdir() if not p.name.startswith('.pending_')};need(actual<=set(binding['slots']),'HOLD_R09_UNPLANNED_CHECKPOINT')
    # Keep incomplete staging directories for audit; never treat them as finished.
    return {k:validate_checkpoint(out,binding,k,validator)[0] for k in sorted(actual)}


def summarize_ibs(rows):
    """Paired available-fold descriptive IBS. Denominators and failures remain visible."""
    groups=defaultdict(list)
    for r in rows:groups[(r['target'],r['arm'],tuple(r['sources']),r['null_id'],r['budget'])].append(r)
    out=[]
    for (target,arm,src,nid,budget),v in sorted(groups.items(),key=lambda z:str(z[0])):
        need(len(v)==50 and {(r['rep'],r['fold']) for r in v}=={(i,j) for i in range(10) for j in range(5)},'HOLD_R09_IBS_50_FOLDS')
        for scheme in SCHEMES:
            for method in L.METHODS:
                scores=[]; paired=[]; reasons=defaultdict(int)
                for r in v:
                    a=r['weights'][scheme][method];b=r['weights'][scheme][L.M0]
                    if a['status']=='EVALUABLE_REFERENCE_VERIFIED':scores.append(a['ibs'])
                    else:reasons[a['reason']]+=1
                    if a['status']==b['status']=='EVALUABLE_REFERENCE_VERIFIED':
                        need(a['grid_sha256']==b['grid_sha256'],'HOLD_R09_IBS_GRID_DRIFT');paired.append(a['ibs']-b['ibs'])
                out.append(dict(target=target,arm=arm,sources=list(src),null_id=nid,budget=budget,scheme=scheme,method=method,planned=50,available=len(scores),missing_reasons=dict(reasons),mean_ibs_available=mean(scores) if scores else None,paired_available=len(paired),mean_delta_ibs_vs_tuned_available=mean(paired) if paired else None,interpretation='DESCRIPTIVE_FOLDS_NOT_INDEPENDENT'))
    return out


def summary_from_checkpoints(out,binding,validator):
    """Only called on complete evaluation roster. Never fit or re-score models."""
    rc=checkpoint_roster(out,binding,validator);need(set(rc)==set(binding['slots']),'HOLD_R09_SUMMARY_INCOMPLETE')
    rows=[];curves=[];sources={};groups=defaultdict(list)
    for key in sorted(rc):
        _,q=validate_checkpoint(out,binding,key,validator)
        if binding['slots'][key]['kind']=='SOURCE':sources[q['source']]=q;continue
        # Retain only aggregation inputs; do not materialize the full Brier time-series
        # and diagnostics for every task in memory. Raw results stay in checkpoints.
        identity=('task_id','target','sources','arm','null_id','rep','fold','budget')
        for r in q['metrics']:
            rows.append(dict({k:r[k] for k in identity},gate_action=r['gate_action'],weights={k:{'uno':v['uno']} for k,v in r['weights'].items()}))
        for r in q['probability']:
            weights={}
            for scheme,methods in r['weights'].items():
                weights[scheme]={m:dict(status=v['status'],ibs=v['ibs'],grid_sha256=c.json_hash(v['grid'])) if v['status']=='EVALUABLE_REFERENCE_VERIFIED' else dict(status=v['status'],reason=v['reason']) for m,v in methods.items()}
            curves.append(dict({k:r[k] for k in identity},weights=weights))
    for r in rows:groups[(r['arm'],tuple(r['sources']),r['null_id'])].append(r)
    summaries=[]
    for (arm,names,nid),v in sorted(groups.items(),key=lambda z:str(z[0])):
        need(len(v)==250 and {(r['rep'],r['fold'],r['budget']) for r in v}=={(i,j,b) for i in range(10) for j in range(5) for b in c.BUDGETS},'HOLD_R09_FULL_ARM_ROSTER')
        for scheme in SCHEMES:
            for lo,hi in CONTRASTS:summaries.append(dict(arm=arm,sources=list(names),null_id=nid,scheme=scheme,low=lo,high=hi,contrast=A.aggregate_pair(v,lo,hi,scheme)))
    single={s['sources'][0]:s['contrast'] for s in summaries if s['arm']=='SINGLE' and s['scheme']=='PRIMARY_POOL' and (s['low'],s['high'])==(10,40)}
    return dict(scope=SCOPE,clinical_authorization=False,synthetic_only=True,rank_master_sha256=binding['rank_master_sha256'],probability_master_sha256=binding['probability_master_sha256'],source=sources,pair_summaries=summaries,strict_target=A.strict_target_summary(single,sorted(sources)),p4=A.p4_baseline_once(rows),ibs_descriptive=summarize_ibs(curves),task_rows=len(rows),source_selection_permitted=False,diagnostic_location='checkpoints/block_*/RESULT.json')


def complete(out,binding,validator,summary_fn):
    rc=checkpoint_roster(out,binding,validator);need(set(rc)==set(binding['slots']),'HOLD_R09_FINAL_INCOMPLETE')
    s=summary_fn(out,binding,validator);p=out/'SUMMARY.json';R.write_or_match(p,s);fsync_dir(out)
    m=dict(scope=SCOPE,binding_sha256=L.sha(out/'EVAL_BINDING.json'),rank_master_sha256=binding['rank_master_sha256'],probability_master_sha256=binding['probability_master_sha256'],receipts={k:L.sha(out/'checkpoints'/k/'RECEIPT.json') for k in sorted(rc)},summary_sha256=L.sha(p),status='COMPLETE_SYNTHETIC_EVALUATION',clinical_authorization=False)
    R.write_or_match(out/'MASTER_EVALUATION_LOCK.json',m);fsync_dir(out);return m


def execute(out,binding,compute,validator,summary_fn,*,max_new=None,verify_only=False,expected_eval=None,pre_finalize=None):
    """Checkpoint protocol. Callers must first authorize full parent locks + official backend.
    Injectable functions used by isolated unit tests, never exposed by the CLI.
    """
    need(max_new is None or type(max_new) is int and max_new>=1 and not verify_only,'HOLD_R09_MAX_NEW')
    if not out.exists():
        need(not verify_only,'HOLD_R09_NO_EVALUATION');out.parent.mkdir(parents=True,exist_ok=True)
        def init(d):
            (d/'checkpoints').mkdir();publish(d/'EVAL_BINDING.json',binding);fsync_dir(d)
        R.atomic_dir(out.parent,out.name,init)
    need(out.is_dir() and not out.is_symlink() and same(read(out/'EVAL_BINDING.json'),binding),'HOLD_R09_EVAL_BINDING')
    need(not (out/'.RUN_MUTEX').is_symlink(),'HOLD_R09_UNSAFE_MUTEX')
    with (out/'.RUN_MUTEX').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need({p.name for p in out.iterdir()}<={'EVAL_BINDING.json','checkpoints','.RUN_MUTEX','SUMMARY.json','MASTER_EVALUATION_LOCK.json'}|{p.name for p in out.iterdir() if p.name.startswith('.pending_')},'HOLD_R09_OUTPUT_ROSTER')
        old=checkpoint_roster(out,binding,validator);mp=out/'MASTER_EVALUATION_LOCK.json';sp=out/'SUMMARY.json'
        if mp.exists():
            need(set(old)==set(binding['slots']),'HOLD_R09_EXISTING_MASTER_INCOMPLETE');m=read(mp)
            need(file_ok(sp) and m==dict(scope=SCOPE,binding_sha256=L.sha(out/'EVAL_BINDING.json'),rank_master_sha256=binding['rank_master_sha256'],probability_master_sha256=binding['probability_master_sha256'],receipts={k:L.sha(out/'checkpoints'/k/'RECEIPT.json') for k in sorted(old)},summary_sha256=L.sha(sp),status='COMPLETE_SYNTHETIC_EVALUATION',clinical_authorization=False),'HOLD_R09_EVALUATION_MASTER_CHANGED')
            if expected_eval is not None:need(L.valid_hash(expected_eval) and L.sha(mp)==expected_eval,'HOLD_R09_EXTERNAL_EVALUATION_DIGEST')
            return dict(status=m['status'],done=len(old),planned=len(binding['slots']),new=0,master_sha256=L.sha(mp))
        need(expected_eval is None,'HOLD_R09_EXPECTED_MASTER_MISSING')
        need(not sp.exists() or set(old)==set(binding['slots']),'HOLD_R09_PREMATURE_SUMMARY')
        count=0
        if not verify_only:
            for k in sorted(binding['slots']):
                if k in old:continue
                if max_new is not None and count>=max_new:break
                result=compute(k);old[k],_=write_checkpoint(out,binding,k,result,validator);count+=1;print('R09_EVALUATED',k,flush=True)
            if set(old)==set(binding['slots']):
                if pre_finalize is not None:pre_finalize()
                complete(out,binding,validator,summary_fn)
        return dict(status='COMPLETE_SYNTHETIC_EVALUATION' if mp.exists() else 'PARTIAL_EVALUATION_NO_SUMMARY',done=len(old),planned=len(binding['slots']),new=count,master_sha256=L.sha(mp) if mp.exists() else None)


def run(parent,prob,out,rank_sha,prob_sha,max_new=None,verify_only=False,expected_eval=None):
    distinct_paths(parent,prob,out);ctx=load_context(parent,prob,rank_sha,prob_sha)
    E.official_api();P.brier_api() # no test double or alternate implementation in CLI
    def confirm():need(same(load_context(parent,prob,rank_sha,prob_sha).binding,ctx.binding),'HOLD_R09_PARENT_CHANGED_BEFORE_FINAL')
    return execute(out,ctx.binding,lambda k:compute_slot(ctx,k),lambda k,q:validate_result(ctx,k,q),summary_from_checkpoints,max_new=max_new,verify_only=verify_only,expected_eval=expected_eval,pre_finalize=confirm)


def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--parent',type=Path,required=True);a.add_argument('--probability',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--expected-parent-master',required=True);a.add_argument('--expected-probability-master',required=True);a.add_argument('--expected-evaluation-master');a.add_argument('--max-new-slots',type=int);a.add_argument('--phase',choices=['evaluate','verify'],default='evaluate');o=a.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    import json
    print(json.dumps(run(o.parent.resolve(),o.probability.resolve(),o.output.resolve(),o.expected_parent_master,o.expected_probability_master,o.max_new_slots,o.phase=='verify',o.expected_evaluation_master),sort_keys=True),flush=True)
if __name__=='__main__':main()
