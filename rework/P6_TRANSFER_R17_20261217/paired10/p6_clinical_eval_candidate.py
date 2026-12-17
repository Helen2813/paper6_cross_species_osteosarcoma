"""Evaluation-only candidate. Official sksurv 0.23.1 is mandatory, not a fallback.
Historical support math is imported byte-for-byte and checked against reference.
The separately vetted environment and final clinical support policy must be locked.
"""
from dataclasses import replace
from pathlib import Path
import importlib.metadata as md
import math
import numpy as np
from p6_clinical_core import require,Hold
from p6_clinical_prediction_lock_candidate import (M0,MF,POS,NEG,SIGN,GATE,METHODS,verify_lock,read,sha,outcome_digest)
from p6_clinical_calibration_candidate import calibration_slope
import P6_06B_SIM_EVAL_CONTRACT_r01 as ev
PIN='026ffb93c9ea63cd3262dce2c99c8801dd06104faa1cc9a0f2590bbf7b2151e8'

def assert_reference_source(): require(sha(Path(ev.__file__))==PIN,'HOLD_HISTORICAL_EVAL_HASH')

def official_api():
    assert_reference_source()
    try: version=md.version('scikit-survival')
    except md.PackageNotFoundError as exc: raise Hold('HOLD_SKSURV_NOT_INSTALLED') from exc
    require(version==ev.REF_VERSION,'HOLD_SKSURV_VERSION')
    from sksurv.metrics import concordance_index_ipcw
    from sksurv.util import Surv
    return concordance_index_ipcw,Surv

def same_tau_support(primary,ref_t,ref_e,test_t):
    """Reweight the exact primary comparison geometry, never select a new tau."""
    if primary.status!='PASS': return replace(primary,status='PRIMARY_SUPPORT_UNAVAILABLE')
    tr,e=ev.survival(ref_t,ref_e); grid,g=ev.censor_km(tr,e)
    # Conservative no-extrapolation rule for sensitivity references. Clinical
    # freeze must approve it; do not rescue a primary failure with new weights.
    if primary.tau>=tr.max(): return replace(primary,status='SENSITIVITY_TAU_OUTSIDE_REFERENCE',weights=None)
    gt=float(ev.km_at(grid,g,primary.tau)); probs=ev.km_at(grid,g,np.asarray(test_t)[primary.i])
    if not math.isfinite(gt) or gt<=0 or not np.isfinite(probs).all() or (probs<=0).any():
        return replace(primary,status='NONPOSITIVE_CENSOR_SUPPORT',g_tau=gt,weights=None)
    with np.errstate(over='ignore',divide='ignore',invalid='ignore'): w=1/np.square(probs)
    if not np.isfinite(w).all() or not np.isfinite(w.sum()): return replace(primary,status='NONFINITE_IPCW',weights=None)
    return replace(primary,g_tau=gt,weights=w)

def support_report(s):
    result={'status':s.status,'tau':s.tau,'g_tau':s.g_tau,'n_test':s.n_test,'pairs':None,'weighted_pair_ess':None,'distinct_earlier_events':None,'distinct_compared_patients':None,'weight_max':None}
    if s.status=='PASS':
        w=s.weights; wn=w/w.sum(); result.update(pairs=len(w),weighted_pair_ess=float(1/np.sum(wn**2)),distinct_earlier_events=len(set(s.i.tolist())),distinct_compared_patients=len(set(s.i.tolist()+s.j.tolist())),weight_max=float(w.max()))
    return result

def score_on_support(s,ref_t,ref_e,test_t,test_e,predictions,*,min_pairs,min_events):
    """Use locked support thresholds supplied by execution manifest; do not tune them.
    Support diagnostic ESS counts weighted pairs, NOT independent observations."""
    require(type(min_pairs) is int and min_pairs>=1 and type(min_events) is int and min_events>=1,'HOLD_SUPPORT_POLICY')
    reference,Surv=official_api() # even a fully unavailable task cannot be called a reference PASS without backend
    sr=support_report(s); values={m:None for m in METHODS}
    if s.status!='PASS': return {'support':sr,'uno':values}
    if sr['pairs']<min_pairs or sr['distinct_earlier_events']<min_events:
        sr['status']='INSUFFICIENT_PREFIT_SUPPORT'; return {'support':sr,'uno':values}
    tr,er=ev.survival(ref_t,ref_e); te,ee=ev.survival(test_t,test_e)
    a,b=Surv.from_arrays(er,tr),Surv.from_arrays(ee,te)
    for m,r in predictions.items():
        rr=np.asarray(r,dtype=float); local=ev.uno_on_support(s,rr)
        official=float(reference(a,b,rr,tau=s.tau,tied_tol=ev.TOL)[0])
        require(math.isfinite(official) and 0<=official<=1 and abs(local-official)<=1e-12,'HOLD_UNO_REFERENCE_MISMATCH:'+m)
        values[m]=official
    if values[POS] is not None and values[NEG] is not None: require(abs(values[POS]+values[NEG]-1)<=1e-12,'HOLD_SIGN_SYMMETRY')
    return {'support':sr,'uno':values}

def evaluate_record(task,record,outcome_mapping,*,min_pairs,min_events,calibration_min_events):
    """Internal evaluator; use through evaluate_locked_batch. No fit or recalibration.
    Slope candidate: actual outer test data administratively censored at common tau;
    events at exactly tau excluded to match strict Uno horizon. This policy is new.
    """
    require(outcome_digest(outcome_mapping)==task['outcome_sha256'],'HOLD_OUTCOME_IDENTITY')
    require(set(outcome_mapping)==set(task['test_ids'])|set(task['pool_ids']),'HOLD_EVAL_ROSTER')
    def rows(names):
        return ev.survival([outcome_mapping[n][0] for n in names],[outcome_mapping[n][1] for n in names])
    pt,pe=rows(task['pool_ids']); tt,te=rows(task['test_ids']); full_t,full_e=rows(sorted(outcome_mapping))
    if task['budget_ids']:
        bt,be=rows(task['budget_ids']); require(int(be.sum())==task['budget'],'HOLD_EVAL_BUDGET_EVENT_BINDING')
    else: bt=be=None
    require(type(calibration_min_events) is int and calibration_min_events>=1,'HOLD_CALIBRATION_SUPPORT_POLICY')
    pred=record['predictions']; primary=ev.evaluation_support(pt,pe,tt,te)
    def score(s,a,b): return score_on_support(s,a,b,tt,te,pred,min_pairs=min_pairs,min_events=min_events)
    result={'PRIMARY_POOL':score(primary,pt,pe),'SENS_FULL_COHORT':score(same_tau_support(primary,full_t,full_e,tt),full_t,full_e)}
    if bt is not None: result['SENS_BUDGET']=score(same_tau_support(primary,bt,be,tt),bt,be)
    else: result['SENS_BUDGET']={'support':{'status':'BUDGET_UNAVAILABLE','tau':primary.tau},'uno':{m:None for m in METHODS}}
    slope={}
    for m in METHODS:
        # Raw source score is not assumed to be a target log-hazard LP.
        scale_ok=m in (M0,MF) or (m==GATE and record['gate'] is not None and record['gate']['action']=='M0')
        if m not in pred or not scale_ok or primary.tau is None:
            slope[m]={'status':'NOT_EVALUABLE','reason':'UNAVAILABLE_OR_UNJUSTIFIED_SCALE_OR_HORIZON'}; continue
        time=np.minimum(tt,primary.tau); event=te&(tt<primary.tau)
        if event.sum()<calibration_min_events:
            slope[m]={'status':'NOT_EVALUABLE','reason':'INSUFFICIENT_EVENTS','events':int(event.sum())}; continue
        slope[m]=calibration_slope(time,event,pred[m],scale_kind='LOG_RELATIVE_HAZARD')
    return {'task_id':task['task_id'],'target':task['target'],'sources':task['sources'],'arm':task['arm'],'null_id':task['null_id'],'rep':task['rep'],'fold':task['fold'],'budget':task['budget'],'gate_action':None if record['gate'] is None else record['gate']['action'],'weights':result,'calibration':slope,'fit_unavailable':record['unavailable']}

def evaluate_locked_batch(directory,expected_sha256,*,expected_freeze_sha256,expected_fit_environment_sha256,expected_plan_sha256,outcomes_by_target,min_pairs,min_events,calibration_min_events):
    official_api()
    lock,plan=verify_lock(directory,expected_sha256,expected_freeze_sha256=expected_freeze_sha256,expected_fit_environment_sha256=expected_fit_environment_sha256,expected_plan_sha256=expected_plan_sha256)
    # No metrics written by this candidate API. Real runner must publish separate
    # immutable evaluator receipt with its environment, policy and lock digest.
    results=[]
    for tid,task in sorted(plan.items()):
        path=Path(directory)/(tid+'.json'); require(sha(path)==lock['receipts'][tid],'HOLD_RECEIPT_CHANGED_AFTER_VERIFY')
        results.append(evaluate_record(task,read(path),outcomes_by_target[task['target']],min_pairs=min_pairs,min_events=min_events,calibration_min_events=calibration_min_events))
    return results
