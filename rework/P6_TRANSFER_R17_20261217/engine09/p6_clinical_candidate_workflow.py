"""Identity-bound API for the candidate components. No real-data runner or approval.
Curated cohort metadata, clearance evidence and eligibility must be established elsewhere.
"""
from dataclasses import dataclass, replace
from p6_clinical_core import (validate_source_binding,validate_budget_binding,validate_transfer_arm,
                             cohort_binding,require,ids,json_hash,source_null_assignments,outcomes)
from p6_clinical_models import fit_baselines,fit_source,fit_transfer_decision

@dataclass(frozen=True)
class BoundSource:
    name: str
    cohort_hash: str
    fitted: object
    fitted_hash: str
    kind: str = 'OBSERVED'
    null_id: int | None = None
    null_receipt_sha256: str | None = None

@dataclass(frozen=True)
class BoundBaseline:
    name: str
    cohort_hash: str
    registry_hash: str
    task_hash: str
    gate_seed: int
    fitted: object
    fitted_hash: str


def fit_bound_source(cohort,x,time,event,row_ids,gene_ids,spec,mapping_sha256,seed):
    ch=validate_source_binding(cohort,row_ids,event)
    m=fit_source(x,time,event,row_ids,gene_ids,spec,mapping_sha256,seed)
    return BoundSource(cohort.name,ch,m,m.sha256)


def fit_bound_null_source(cohort,x,time,event,row_ids,gene_ids,spec,mapping_sha256,init_seed,strata,null_seeds,null_id):
    """Validate observed patient roster first, then move *joint* time/event records.
    Keep the same source initialization seed as the observed fit (candidate convention).
    Exact seeds/strata/null roster must be frozen externally before real execution.
    """
    ch=validate_source_binding(cohort,row_ids,event)
    names=ids(row_ids); t,e=outcomes(time,event)
    require(len(t)==len(names) and type(null_id) is int and 1<=null_id<=20,'HOLD_NULL_ID_OR_SHAPE')
    strata=tuple(strata); null_seeds=tuple(null_seeds)
    roster=source_null_assignments(names,strata,null_seeds); a=roster[null_id-1]
    ii={n:i for i,n in enumerate(names)}
    donor=[ii[a['recipient_to_donor'][n]] for n in names]
    m=fit_source(x,t[donor],e[donor],names,gene_ids,spec,mapping_sha256,init_seed)
    receipt=json_hash({'all_assignments':[r['sha256'] for r in roster],'seeds':list(null_seeds),
                       'strata':list(strata),'row_ids':names,'null_id':null_id,'assignment':a['sha256']})
    return BoundSource(cohort.name,ch,m,m.sha256,'NULL',null_id,receipt)


def fit_bound_baseline(cohort,registry,rep,fold,budget,x,time,event,row_ids,gene_ids,spec,mapping_sha256):
    row=validate_budget_binding(cohort,registry,rep,fold,budget,row_ids,event)
    m=fit_baselines(x,time,event,row_ids,gene_ids,spec,mapping_sha256,row['inner_validation'])
    return BoundBaseline(cohort.name,cohort_binding(cohort),registry['sha256'],json_hash(row),row['gate_seed'],m,m.sha256)


def fit_bound_transfer(cohorts,clearance,target,baseline,bound_sources,arm,x,time,event,row_ids,gene_ids,*,null_control=False):
    sources=tuple(sorted(bound_sources,key=lambda s:s.name)); names=tuple(s.name for s in sources)
    validate_transfer_arm(cohorts,clearance,target,names,arm)
    require(type(null_control) is bool,'HOLD_NULL_CONTROL_FLAG')
    if null_control:
        require(arm=='SINGLE' and len(sources)==1 and sources[0].kind=='NULL' and sources[0].null_receipt_sha256 is not None,
                'HOLD_NULL_ARM_BINDING')
    else: require(all(s.kind=='OBSERVED' for s in sources),'HOLD_NULL_AS_OBSERVED')
    by={c.name:c for c in cohorts}
    require(baseline.name==target and baseline.cohort_hash==cohort_binding(by[target]) and
            baseline.fitted.sha256==baseline.fitted_hash,'HOLD_BOUND_BASELINE_CHANGED')
    for s in sources:
        require(s.cohort_hash==cohort_binding(by[s.name]) and s.fitted.sha256==s.fitted_hash,
                'HOLD_BOUND_SOURCE_CHANGED')
    # Shared gate seed for paired source-arm comparisons on identical target budget.
    decision=fit_transfer_decision(baseline.fitted,[s.fitted for s in sources],x,time,event,row_ids,gene_ids,baseline.gate_seed)
    return replace(decision,gate=dict(decision.gate,arm=arm,bound_sources=list(names),null_control=null_control,
                 null_id=sources[0].null_id if null_control else None,
                 null_receipt_sha256=sources[0].null_receipt_sha256 if null_control else None))
