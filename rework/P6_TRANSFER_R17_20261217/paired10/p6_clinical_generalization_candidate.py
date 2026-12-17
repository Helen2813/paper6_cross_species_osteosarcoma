"""R03 candidate: supplementary apparent-risk receipts and training-only source scale.
No clinical fitting runner. Primary R02 scores/metrics untouched. Diagnostic capture
uses only a fitted decision, budget rows and test X for inference. Evaluation reads
locked diagnostic receipts; cannot alter fitted models or primary predictions.
"""
from pathlib import Path
from datetime import datetime,timezone
import math
import numpy as np
from scipy.optimize import brentq
from p6_clinical_core import require,ids,outcomes,array_hash,json_hash,matrix,EPS
from p6_clinical_models import Breslow
from p6_clinical_prediction_lock_candidate import (M0,MF,POS,NEG,SIGN,GATE,METHODS,verify_lock,validate_record,write_new,read,sha,outcome_digest)
from p6_clinical_eval_candidate import score_on_support,official_api
from p6_clinical_calibration_candidate import calibration_slope
import P6_06B_SIM_EVAL_CONTRACT_r01 as hist


def fit_nonnegative_scale(t,e,oriented_score):
    """Unpenalized one-variable Breslow on budget only. Boundary zero is not
    an evaluable calibration slope; separation is unavailable, not rescued.
    Optimize on centered standardized score, return slope on original score.
    """
    t,e=outcomes(t,e); s=np.asarray(oriented_score,dtype=float)
    require(s.shape==t.shape and np.isfinite(s).all(),'HOLD_SCALE_SCORE')
    sd=float(s.std()); n=len(t); E=int(e.sum())
    base={'n':n,'events':E,'tie_method':'BRESLOW','fit_scope':'BUDGET_ONLY'}
    if E==0 or not math.isfinite(sd) or sd<=EPS: return dict(base,status='NOT_EVALUABLE',reason='NO_EVENT_OR_CONSTANT_SCORE',gamma=None)
    co=Breslow(((s-s.mean())/sd)[:,None],t,e)
    def grad(beta):return float(co.ell_grad(np.array([beta]))[1][0])
    g0=grad(0.)
    if g0<=1e-10: return dict(base,status='BOUNDARY_ZERO',reason='NONPOSITIVE_SCORE_AT_ZERO',gamma=0.)
    hi=1.
    for _ in range(11):
        if grad(hi)<-1e-10:
            root=float(brentq(grad,0.,hi,xtol=1e-12)); gamma=root/sd
            require(math.isfinite(gamma) and gamma>0 and abs(grad(root))<=1e-7,'HOLD_SCALE_ROOT')
            return dict(base,status='FINITE_POSITIVE',gamma=gamma,gradient=grad(root))
        hi*=2
    return dict(base,status='NOT_EVALUABLE',reason='NO_FINITE_POSITIVE_ROOT_OR_SEPARATION',gamma=None)


def validate_diagnostic(task,record,diag):
    validate_record(record,task)
    require(set(diag)=={'task_id','parent_record_sha256','budget_ids','status','reason','apparent','scale','scaled_test_lp'},'HOLD_DIAG_SCHEMA')
    require(diag['task_id']==task['task_id'] and diag['parent_record_sha256']==json_hash(record) and tuple(diag['budget_ids'])==tuple(task['budget_ids']),'HOLD_DIAG_PARENT')
    if diag['status']=='UNAVAILABLE':
        require(isinstance(diag['reason'],str) and bool(diag['reason'].strip()) and not diag['apparent'] and diag['scale'] is None and diag['scaled_test_lp'] is None,'HOLD_UNAVAILABLE_DIAG')
        return diag
    require(diag['status']=='CAPTURED' and diag['reason'] is None and task['budget_ids'] and set(diag['apparent'])==set(record['predictions'])==set(METHODS),'HOLD_DIAG_METHODS')
    p={m:np.asarray(v,dtype=float) for m,v in diag['apparent'].items()}
    require(all(v.shape==(len(task['budget_ids']),) and np.isfinite(v).all() for v in p.values()),'HOLD_DIAG_VALUES')
    g=record['gate']; require(g is not None,'HOLD_DIAG_GATE')
    orient=POS if g['forced']=='POS' else NEG; action=M0 if g['action']=='M0' else orient
    require(np.array_equal(p[POS],-p[NEG]) and np.array_equal(p[SIGN],p[orient]) and np.array_equal(p[GATE],p[action]),'HOLD_DIAG_ROUTING')
    s=diag['scale']; require(isinstance(s,dict) and s['fit_scope']=='BUDGET_ONLY' and s['n']==len(task['budget_ids']) and s['events']==task['budget'],'HOLD_SCALE_SCOPE')
    gamma=s['gamma']; scaled=diag['scaled_test_lp']
    if s['status']=='FINITE_POSITIVE':
        require(type(gamma) in (float,int) and math.isfinite(gamma) and gamma>0,'HOLD_GAMMA')
        expect=gamma*np.asarray(record['predictions'][SIGN],dtype=float)
        require(np.isfinite(expect).all() and np.array_equal(np.asarray(scaled,dtype=float),expect),'HOLD_SCALED_TEST_SCORE')
    else:
        require((s['status']=='BOUNDARY_ZERO' and gamma==0.) or (s['status']=='NOT_EVALUABLE' and gamma is None),'HOLD_SCALE_STATUS')
        require(scaled is None,'HOLD_SCALED_UNAVAILABLE')
    return diag


def unavailable_diagnostic(task,record,reason):
    d=dict(task_id=task['task_id'],parent_record_sha256=json_hash(record),budget_ids=list(task['budget_ids']),status='UNAVAILABLE',reason=reason,apparent={},scale=None,scaled_test_lp=None)
    return validate_diagnostic(task,record,d)


def capture_diagnostic(task,record,decision,x_budget,time,event,budget_ids,gene_ids,x_test,test_ids):
    """Run before evaluation. No test outcomes, pool-only data, or evaluator calls.
    The R03 convention binds fit_sha256 to decision.sha256; actual runner must
    approve this convention and bind canonical matrix identity in its freeze.
    """
    validate_record(record,task); b=decision.baseline; t,e=outcomes(time,event)
    require(tuple(ids(budget_ids))==tuple(task['budget_ids']) and tuple(ids(test_ids))==tuple(task['test_ids']),'HOLD_DIAG_ROW_ORDER')
    x=matrix(x_budget,len(gene_ids)); tx=matrix(x_test,len(gene_ids))
    require(len(t)==len(x)==len(budget_ids) and len(tx)==len(test_ids) and int(e.sum())==task['budget'],'HOLD_DIAG_BUDGET')
    require(json_hash(ids(budget_ids))==b.transform.train_ids_sha256 and array_hash(x)==b.transform.train_x_sha256 and json_hash({'t':array_hash(t),'e':array_hash(e)})==b.training_outcome_sha256,'HOLD_DIAG_TRAINING_BINDING')
    require(decision.sha256==record['fit_sha256'] and decision.gate==record['gate'],'HOLD_DIAG_FIT_BINDING')
    outer=decision.predict(tx,gene_ids); apparent=decision.predict(x,gene_ids)
    require(set(outer)==set(record['predictions']) and all(np.array_equal(v,np.asarray(record['predictions'][k],dtype=float)) for k,v in outer.items()),'HOLD_DIAG_OUTER_REPLAY')
    scale=fit_nonnegative_scale(t,e,apparent[SIGN]); lp=None
    if scale['status']=='FINITE_POSITIVE': lp=(scale['gamma']*outer[SIGN]).tolist()
    d=dict(task_id=task['task_id'],parent_record_sha256=json_hash(record),budget_ids=list(budget_ids),status='CAPTURED',reason=None,apparent={m:v.tolist() for m,v in apparent.items()},scale=scale,scaled_test_lp=lp)
    return validate_diagnostic(task,record,d)


def _parents(directory,parent_sha,bindings):
    lock,plan=verify_lock(directory,parent_sha,**bindings)
    records={}
    for k in plan:
        p=Path(directory)/(k+'.json');require(sha(p)==lock['receipts'][k],'HOLD_DIAG_RECEIPT_CHANGED');records[k]=read(p)
    return plan,records


def _validate_all(plan,records,diagnostics):
    by={r['task_id']:r for r in diagnostics}
    require(len(by)==len(diagnostics) and set(by)==set(plan),'HOLD_DIAG_ROSTER')
    base={}
    for k,d in by.items():
        validate_diagnostic(plan[k],records[k],d)
        if d['status']=='CAPTURED':
            t=plan[k]; key=(t['target'],t['rep'],t['fold'],t['budget']); p=d['apparent']; v=tuple(np.asarray(p[m],dtype=float).tobytes() for m in (M0,MF))
            require(base.setdefault(key,v)==v,'HOLD_DIAG_BASELINE_DRIFT')
    return by


def publish_diagnostics(path,directory,parent_sha,diagnostics,**bindings):
    """Append-only sidecar; pin its digest separately before evaluation."""
    plan,records=_parents(directory,parent_sha,bindings); _validate_all(plan,records,diagnostics)
    d=dict(scope='CANDIDATE_DIAGNOSTIC_PREDICTIONS_ONLY',parent_lock_sha256=parent_sha,bindings=bindings,records=diagnostics,scientific_metrics_computed=False,utc=datetime.now(timezone.utc).isoformat())
    write_new(Path(path),d);return sha(path)


def evaluate_diagnostics(path,expected_sha,directory,parent_sha,*,outcomes_by_target,min_pairs,min_events,calibration_min_events,**bindings):
    """Evaluation-only. Both metrics use historical q80(pool event times) and
    pool censoring KM; apparent and outer compare different patients, not paired
    per-subject outcomes. Only an approved, separately hashed runner may publish
    scientific results. No metric fallback if official library is unavailable.
    """
    official_api();require(sha(path)==expected_sha,'HOLD_DIAG_DIGEST')
    d=read(path);require(d['scope']=='CANDIDATE_DIAGNOSTIC_PREDICTIONS_ONLY' and d['parent_lock_sha256']==parent_sha and d['bindings']==bindings and d['scientific_metrics_computed'] is False,'HOLD_DIAG_LOCK_PARENT')
    plan,records=_parents(directory,parent_sha,bindings);by=_validate_all(plan,records,d['records']);ret=[]
    require(type(calibration_min_events) is int and calibration_min_events>=1,'HOLD_CALIBRATION_SUPPORT_POLICY')
    for k,t in sorted(plan.items()):
        v=by[k];r=records[k]; om=outcomes_by_target[t['target']]; require(outcome_digest(om)==t['outcome_sha256'] and set(om)==set(t['pool_ids'])|set(t['test_ids']),'HOLD_DIAG_OUTCOME_IDENTITY')
        result=dict(task_id=k,target=t['target'],sources=t['sources'],arm=t['arm'],null_id=t['null_id'],rep=t['rep'],fold=t['fold'],budget=t['budget'],status=v['status'])
        if v['status']=='UNAVAILABLE':ret.append(dict(result,reason=v['reason'],gap={m:None for m in METHODS}));continue
        def rows(names):return hist.survival([om[n][0] for n in names],[om[n][1] for n in names])
        pt,pe=rows(t['pool_ids']);bt,be=rows(t['budget_ids']);tt,te=rows(t['test_ids']);require(int(be.sum())==t['budget'],'HOLD_DIAG_EVENT_COUNT')
        a=hist.evaluation_support(pt,pe,bt,be);o=hist.evaluation_support(pt,pe,tt,te)
        require(a.tau==o.tau,'HOLD_DIAG_HORIZON_DRIFT')
        def score(s,st,se,p):
            y=score_on_support(s,pt,pe,st,se,p,min_pairs=min_pairs,min_events=min_events); y.update(n=len(st),events=int(se.sum()),censors=int((~se).sum()));return y
        ar=score(a,bt,be,v['apparent']);or_=score(o,tt,te,r['predictions']);gap={m:ar['uno'][m]-or_['uno'][m] if None not in (ar['uno'][m],or_['uno'][m]) else None for m in METHODS}
        slope={'status':'NOT_EVALUABLE','reason':'NO_VALID_SCALE_OR_HORIZON'}
        if v['scaled_test_lp'] is not None and o.status=='PASS' and o.tau is not None:
            et=te&(tt<o.tau)
            if et.sum()>=calibration_min_events:slope=calibration_slope(np.minimum(tt,o.tau),et,v['scaled_test_lp'],scale_kind='LOG_RELATIVE_HAZARD')
            else:slope={'status':'NOT_EVALUABLE','reason':'INSUFFICIENT_EVENTS','events':int(et.sum())}
        ret.append(dict(result,apparent=ar,outer=or_,gap=gap,paired_gap_difference_sign_vs_m0=gap[SIGN]-gap[M0] if None not in (gap[SIGN],gap[M0]) else None,paired_gap_difference_gate_vs_m0=gap[GATE]-gap[M0] if None not in (gap[GATE],gap[M0]) else None,source_scale=v['scale'],scaled_sign_slope=slope,interpretation='Descriptive resubstitution minus held-out discrimination on common metric/horizon/reference. Different patients/model complexity; not an isolated overfitting estimate.'))
    return ret
