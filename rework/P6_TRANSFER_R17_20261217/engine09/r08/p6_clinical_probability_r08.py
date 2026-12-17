"""Additive R08 candidate: training-only Breslow probabilities, locked IPCW IBS.
No clinical runner or approval. No modification of the parent rank predictions.
"""
from pathlib import Path
import math
import importlib.metadata as md
import numpy as np
from scipy.special import logsumexp
import p6_clinical_core as c
import p6_clinical_prediction_lock_candidate as L
import p6_clinical_generalization_candidate as G
import p6_clinical_eval_candidate as E
import P6_06B_SIM_EVAL_CONTRACT_r01 as H

POLICY={'status':'PROPOSED_NOT_FROZEN','grid_points':51,'lower':'Q10_POOL_OBSERVED_TIME_LINEAR','upper':'HISTORICAL_Q80_POOL_EVENT_TAU','baseline':'BRESLOW_BUDGET_ONLY','scale':'ORIENTED_NONNEGATIVE_COX_BUDGET_ONLY','ipcw':'REVERSE_KM_OUTER_POOL_PRIMARY','integration':'TRAPEZOID_DIVIDED_BY_GRID_SPAN','support':'FIXED_GRID_NO_SHRINK; NO_BASELINE_EXTRAPOLATION; POSITIVE_G_FOR_CONTRIBUTING_ROWS','tail':'ADMIN_CENSOR_AFTER_GRID_AT_NEXTAFTER_TAU','calibration':'PREDICTED_SURVIVAL_MEAN_MINUS_IPCW_OBSERVED_SURVIVAL','min_contributing_events':2,'min_contributing_controls':2,'interpretation':'DESCRIPTIVE_NOT_SELECTION; SMALL_EVENT_BASELINE_IMPRECISE'}

def grid_for_pool(pool_ids,pool_outcomes):
    names=c.ids(pool_ids);c.require(set(names)==set(pool_outcomes),'HOLD_R08_POOL_ROSTER')
    t,e=H.survival([pool_outcomes[n][0] for n in names],[pool_outcomes[n][1] for n in names]);tau=H.train_tau(t,e);lo=float(np.quantile(t,.1,method='linear'))
    if tau is None or lo>=tau:return dict(status='NOT_EVALUABLE',reason='NO_COMMON_GRID',times=[],tau=tau,pool_sha256=L.outcome_digest(pool_outcomes))
    times=np.linspace(lo,tau,POLICY['grid_points']);c.require(np.all(np.diff(times)>0),'HOLD_R08_GRID_NUMERIC')
    return dict(status='READY',reason=None,times=times.tolist(),tau=tau,pool_sha256=L.outcome_digest(pool_outcomes))

def breslow_curve(t,e,train_lp,test_lp,times):
    t,e=H.survival(t,e);x=np.asarray(train_lp,dtype=float);y=np.asarray(test_lp,dtype=float);times=np.asarray(times,dtype=float)
    c.require(x.shape==t.shape and y.ndim==1 and np.isfinite(x).all() and np.isfinite(y).all(),'HOLD_R08_LP')
    c.require(times.ndim==1 and len(times)>=2 and np.isfinite(times).all() and (times>0).all() and (np.diff(times)>0).all(),'HOLD_R08_TIME_GRID')
    if not e.any():return dict(status='NOT_EVALUABLE',reason='NO_BUDGET_EVENTS')
    if times[-1]>t.max():return dict(status='NOT_EVALUABLE',reason='GRID_BEYOND_BUDGET_FOLLOWUP')
    # Shift by a training-derived constant for numerical stability; store log cumulative hazard.
    center=float(x.max());z=x-center;test=y-center
    if not np.isfinite(z).all() or not np.isfinite(test).all():return dict(status='NOT_EVALUABLE',reason='LP_CENTERING_NONFINITE')
    u,d=np.unique(t[e],return_counts=True)
    loginc=np.array([math.log(int(k))-logsumexp(z[t>=v]) for v,k in zip(u,d)])
    logcum=np.logaddexp.accumulate(loginc)
    if not np.isfinite(logcum).all():return dict(status='NOT_EVALUABLE',reason='BASELINE_NONFINITE')
    j=np.searchsorted(u,times,side='right')-1
    # No non-finite JSON; None denotes exactly zero cumulative hazard.
    h=[None if i<0 else float(logcum[i]) for i in j]
    out=dict(status='CAPTURED',reason=None,train_lp_center=center,log_cumhaz=h,test_centered_lp=test.tolist(),n_events=int(e.sum()),max_budget_time=float(t.max()))
    reconstruct(out,len(y),len(times));return out

def reconstruct(m,n,nt):
    c.require(m['status']=='CAPTURED','HOLD_R08_UNAVAILABLE_CURVE');h=m['log_cumhaz'];y=np.asarray(m['test_centered_lp'],dtype=float)
    c.require(len(h)==nt and y.shape==(n,) and np.isfinite(y).all() and math.isfinite(m['train_lp_center']),'HOLD_R08_CURVE_SHAPE')
    hh=np.array([-np.inf if v is None else v for v in h],dtype=float)
    c.require(all(v is None or math.isfinite(v) for v in h) and np.all(hh[1:]>=hh[:-1]),'HOLD_R08_HAZARD_MONOTONICITY')
    # exp(-exp(a)): for positive overflow, the exact limiting survival is zero.
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):p=np.exp(-np.exp(y[:,None]+hh[None,:]))
    c.require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and np.all(p[:,1:]<=p[:,:-1]),'HOLD_R08_SURVIVAL_MONOTONICITY');return p

def unavailable(reason):return dict(status='NOT_EVALUABLE',reason=reason)

def capture(task,record,diag,budget_outcomes,grid):
    """No test outcomes argument. Only budget outcomes fit scale/baseline.
    grid is fixed from outer training pool and cannot influence scale fitting.
    Requires previously verified R07 diagnostic and prediction receipts.
    """
    G.validate_diagnostic(task,record,diag);names=c.ids(task['budget_ids']);c.require(set(budget_outcomes)==set(names),'HOLD_R08_BUDGET_ROSTER')
    out=dict(task_id=task['task_id'],parent_record_sha256=c.json_hash(record),parent_diagnostic_sha256=c.json_hash(diag),grid_sha256=c.json_hash(grid),budget_sha256=L.outcome_digest(budget_outcomes) if names else None,methods={})
    m=out['methods'];
    if not names or diag['status']!='CAPTURED' or grid['status']!='READY':
        reason='NO_BUDGET' if not names else 'PARENT_APPARENT_UNAVAILABLE' if diag['status']!='CAPTURED' else 'NO_COMMON_GRID';m.update({k:unavailable(reason) for k in L.METHODS});return out
    t,e=H.survival([budget_outcomes[n][0] for n in names],[budget_outcomes[n][1] for n in names]);c.require(int(e.sum())==task['budget'],'HOLD_R08_EVENT_COUNT')
    p=record['predictions'];a=diag['apparent'];times=grid['times']
    for k in (L.M0,L.MF):
        m[k]=breslow_curve(t,e,a[k],p[k],times)
        if m[k]['status']=='CAPTURED':m[k]['scale']=dict(status='TARGET_LP',gamma=1.)
    orient=L.POS if record['gate']['forced']=='POS' else L.NEG
    for k in (L.POS,L.NEG):
        sc=G.fit_nonnegative_scale(t,e,a[k]);
        if k==orient:c.require(sc==diag['scale'],'HOLD_R08_PARENT_SCALE_DRIFT')
        gamma=sc['gamma']
        if gamma is None:m[k]=dict(unavailable('SCALE_UNAVAILABLE'),scale=sc);continue
        m[k]=breslow_curve(t,e,gamma*np.asarray(a[k]),gamma*np.asarray(p[k]),times);m[k]['scale']=sc
    m[L.SIGN]=dict(m[orient]);m[L.GATE]=dict(m[L.M0] if record['gate']['action']=='M0' else m[orient]);return out

def validate_capture(task,record,diag,grid,q,budget_outcomes):
    # Recompute from exact permitted parent arrays; no test outcomes or new learning of rank models.
    c.require(q==capture(task,record,diag,budget_outcomes,grid),'HOLD_R08_CAPTURE_REPLAY');return q

def brier_api():
    _,Surv=E.official_api()
    from sksurv.metrics import brier_score,integrated_brier_score
    return brier_score,integrated_brier_score,Surv

def local_brier(ref_t,ref_e,test_t,test_e,times,prob):
    """Independent candidate formula. Never publish as official without parity.
    Censored <= t contribute zero. All n remain denominator; no clipping weights.
    """
    rt,re=H.survival(ref_t,ref_e);tt,te=H.survival(test_t,test_e);ts=np.asarray(times,dtype=float);p=np.asarray(prob,dtype=float)
    c.require(ts.ndim==1 and len(ts)>=2 and np.isfinite(ts).all() and np.all(np.diff(ts)>0) and p.shape==(len(tt),len(ts)) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'HOLD_R08_BRIER_INPUT')
    if ts[0]<tt.min() or ts[-1]>=tt.max() or ts[-1]>=rt.max():return unavailable('GRID_OUTSIDE_REFERENCE_OR_TEST_SUPPORT')
    gtime,gval=H.censor_km(rt,re);gt=H.km_at(gtime,gval,ts);gy=H.km_at(gtime,gval,tt);bs=[];diag=[]
    if (gt<=0).any() or not np.isfinite(gt).all():return unavailable('NONPOSITIVE_GRID_CENSOR_SUPPORT')
    for j,u in enumerate(ts):
        case=(tt<=u)&te;control=tt>u
        if not np.isfinite(gy[case]).all() or (gy[case]<=0).any():return unavailable('NONPOSITIVE_EVENT_CENSOR_SUPPORT')
        with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
            wc=1/gy[case];wn=1/gt[j];v=float((np.sum(p[case,j]**2*wc)+np.sum((1-p[control,j])**2*wn))/len(tt));obs=float(control.sum()*wn/len(tt));weights=np.r_[wc,np.repeat(wn,int(control.sum()))];wmax=float(weights.max()) if len(weights) else 0.
        if not math.isfinite(v) or not math.isfinite(obs) or not math.isfinite(wmax):return unavailable('NONFINITE_IPCW')
        bs.append(v);diag.append(dict(time=float(u),cases=int(case.sum()),controls=int(control.sum()),censored_before_or_at=int((~case&~control).sum()),g_time=float(gt[j]),max_contributing_weight=wmax,predicted_survival_mean=float(p[:,j].mean()),ipcw_observed_survival=obs,calibration_in_large_survival_difference=float(p[:,j].mean()-obs)))
    # Do not clip IPCW Brier or IPCW observed survival (finite-sample estimates may exceed 1).
    # The grid is unchanged; unsupported endpoints do not trigger a rescue window.
    if diag[-1]['cases']<POLICY['min_contributing_events'] or diag[-1]['controls']<POLICY['min_contributing_controls']:return unavailable('INSUFFICIENT_HORIZON_EVENTS_OR_CONTROLS')
    ibs=float(np.sum(np.diff(ts)*(np.asarray(bs[1:])+np.asarray(bs[:-1]))*.5)/(ts[-1]-ts[0]));c.require(math.isfinite(ibs),'HOLD_R08_IBS_NONFINITE')
    return dict(status='EVALUABLE_LOCAL_ONLY',reason=None,brier=bs,ibs=ibs,diagnostics=diag,n_test=len(tt),grid=ts.tolist())

def tail_truncate(test_t,test_e,tau):
    t,e=H.survival(test_t,test_e);cap=float(np.nextafter(tau,np.inf));c.require(math.isfinite(cap) and cap>tau,'HOLD_R08_TAIL');return np.minimum(t,cap),e&(t<=tau)

def reference_brier(ref_t,ref_e,test_t,test_e,times,prob):
    bs,ibs,Surv=brier_api();local=local_brier(ref_t,ref_e,test_t,test_e,times,prob)
    if local['status']!='EVALUABLE_LOCAL_ONLY':return local
    # The backend queries G for every test time, including irrelevant times beyond tau.
    # Administrative truncation strictly AFTER tau preserves all Brier masks/weights.
    tt,te=tail_truncate(test_t,test_e,float(times[-1]));rt,re=H.survival(ref_t,ref_e)
    a,b=Surv.from_arrays(re,rt),Surv.from_arrays(te,tt)
    try: ts,v=bs(a,b,prob,times);iv=float(ibs(a,b,prob,times))
    except (ValueError,ArithmeticError) as ex: raise c.Hold('HOLD_R08_REFERENCE_REJECTED_SUPPORTED_FIXTURE:'+str(ex)) from ex
    c.require(np.array_equal(ts,np.asarray(times)) and np.isfinite(v).all() and math.isfinite(iv) and np.max(np.abs(v-local['brier']))<=1e-12 and abs(iv-local['ibs'])<=1e-12,'HOLD_R08_BRIER_REFERENCE_MISMATCH')
    return dict(local,status='EVALUABLE_REFERENCE_VERIFIED',brier=v.tolist(),ibs=iv,reference_version=H.REF_VERSION)
