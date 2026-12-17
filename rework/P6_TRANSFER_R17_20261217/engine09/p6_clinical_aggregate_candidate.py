"""Candidate aggregation of already locked/evaluated outer folds. No fitting.
P3a is original r06 conditional prediction; P3b is a distinct policy endpoint.
Clinical hierarchy of P3b remains PROPOSED pending historical gate-support audit.
"""
import math, statistics as st
from p6_clinical_core import require,ids,BUDGETS
from p6_clinical_prediction_lock_candidate import M0,MF,POS,NEG,SIGN,GATE
N=50
HARM=-.02

def mean(a): return st.mean(a) if a else None

def finite_metric(v):
    require(v is None or (type(v) in (int,float) and math.isfinite(v) and 0<=v<=1),'HOLD_INVALID_CONCORDANCE')
    return v

def derive(row, scheme='PRIMARY_POOL'):
    u=row['weights'][scheme]['uno']; a=row['gate_action']
    require(a in ('M0','POS','NEG',None),'HOLD_GATE_ACTION')
    c,cf,p,n,s,g=[finite_metric(u[k]) for k in (M0,MF,POS,NEG,SIGN,GATE)]
    if p is not None and n is not None: require(abs(p+n-1)<=1e-12,'HOLD_SIGN_METRIC_SYMMETRY')
    if a is None: require(g is None,'HOLD_UNKNOWN_GATE_METRIC')
    elif g is not None:
        dep=c if a=='M0' else p if a=='POS' else n
        require(dep is not None and abs(g-dep)<=1e-12,'HOLD_GATE_METRIC_ROUTING')
    if a in ('POS','NEG') and s is not None:
        dep=p if a=='POS' else n; require(dep is not None and abs(s-dep)<=1e-12,'HOLD_FORCED_GATE_SIGN')
    U=s-c if s is not None and c is not None else None
    A=None if a is None else int(a!='M0')
    # The joint indicator is known zero for a documented valid abstention,
    # as an authorization-policy event, not a claim that a fallback fit worked.
    joint=None if A is None or (A==1 and U is None) else int(A==1 and U is not None and U<=HARM)
    return {'U':U,'A':A,'J':joint,'U_pm':max(p,n)-c if None not in (p,n,c) else None,
            'regret':max(p,n)-s if None not in (p,n,s) else None,
            'U_gate':g-c if None not in (g,c) else None,'P4':c-cf if None not in (c,cf) else None}

def rate_bounds(n,count,planned):
    require(0<=count<=n<=planned,'HOLD_RATE_DENOMINATOR')
    return {'known':n,'count':count,'observed_rate':count/n if n else None,'full_planned_bounds':[count/planned,(count+planned-n)/planned]}

def full_bounds(records):
    require(len(records)==N,'HOLD_50_FOLD_DENOMINATOR')
    a=[x['A'] for x in records]; j=[x['J'] for x in records]
    known_auth=sum(x==1 for x in a); unknown_auth=sum(x is None for x in a)
    auth_known_u=[x for x in records if x['A']==1 and x['U'] is not None]
    h=sum(x['U']<=HARM for x in auth_known_u); unknown_known_auth=known_auth-len(auth_known_u)
    # Extreme conditional fraction allows missing gate decisions to be authorized,
    # all with harm (upper) or no harm (lower). If no possible authorization,
    # conditional harm is undefined, not zero. Bounds are identification bounds,
    # not CIs and do not establish that any authorized decision exists.
    max_auth=known_auth+unknown_auth
    bounds=None if max_auth==0 else [h/max_auth,(h+unknown_known_auth+unknown_auth)/max_auth]
    u=[x['U'] for x in records if x['U'] is not None]; upm=[x['U_pm'] for x in records if x.get('U_pm') is not None]; ug=[x['U_gate'] for x in records if x.get('U_gate') is not None]
    return {'P1':{'known':len(u),'observed_mean':mean(u),'full_planned_bounds':[(sum(u)-(N-len(u)))/N,(sum(u)+(N-len(u)))/N]},
            'oracle_both_harm':rate_bounds(len(upm),sum(x<=HARM for x in upm),N),
            'gated_utility':{'known':len(ug),'observed_mean':mean(ug),'full_planned_bounds':[(sum(ug)-(N-len(ug)))/N,(sum(ug)+(N-len(ug)))/N]},
            'authorized_catastrophic_harm':{'harmful':sum(x['U']<=-.05 for x in auth_known_u),'authorized_evaluable':len(auth_known_u)},
            'P2':rate_bounds(sum(x is not None for x in a),known_auth,N),
            'P3b':rate_bounds(sum(x is not None for x in j),sum(x==1 for x in j),N),
            'P3a':{'authorized_known':known_auth,'authorized_evaluable':len(auth_known_u),'harmful':h,'unknown_gate':unknown_auth,'known_authorized_missing_utility':unknown_known_auth,'observed_rate':h/len(auth_known_u) if auth_known_u else None,'full_planned_conditional_bounds_if_authorization_exists':bounds}}

def complete_reps(a,b,fields):
    return [r for r in range(10) if all(all(a[(r,f)][k] is not None and b[(r,f)][k] is not None for k in fields) for f in range(5))]

def contrast(a,b,*,min_reps=8,min_auth=10):
    """Direction on the paired 10→40 contrast by default; a,b are complete planned
    50-row ledgers, missing values explicit. Other contrasts are descriptive.
    P1: low-high; P2/P3: high-low. P3b is not used to rescue P3a.
    """
    require(type(min_reps) is int and 1<=min_reps<=10 and type(min_auth) is int and 1<=min_auth<=50,'HOLD_CONTRAST_SUPPORT')
    expected={(r,f) for r in range(10) for f in range(5)}
    require(set(a)==set(b)==expected,'HOLD_50_FOLD_REGISTRY')
    out={'low_full_planned':full_bounds(list(a.values())),'high_full_planned':full_bounds(list(b.values()))}
    def result(name,fields,func,direction,auth=False):
        rr=complete_reps(a,b,fields); common=[(r,f) for r in rr for f in range(5)]
        partial=[k for k in sorted(expected) if all(a[k][s] is not None and b[k][s] is not None for s in fields)]
        def summary(keys):
            l,h=func([a[k] for k in keys]),func([b[k] for k in keys]); return {'low':l,'high':h,'signed_difference':direction(l,h) if None not in (l,h) else None,'common_folds':len(keys)}
        strict=summary(common); counts=[sum(x[k]['A']==1 for k in common) for x in (a,b)] if auth else None
        partial_auth=[sum(x[k]['A']==1 for k in partial) for x in (a,b)] if auth else None
        # Same number of folds per complete repetition: equal fold mean equals equal repetition mean.
        valid=len(rr)>=min_reps and (not auth or min(counts)>=min_auth) and strict['signed_difference'] is not None
        out[name]=dict(strict,complete_repetitions=rr,incomplete_repetitions=sorted(set(range(10))-set(rr)),authorization_counts=counts,
             repetition_summaries=[dict(rep=r,**summary([(r,f) for f in range(5)])) for r in rr],partial_sensitivity=dict(summary(partial),authorization_counts=partial_auth),
             status='EVALUABLE' if valid else 'NOT_EVALUABLE',strict_direction_for_target_aggregation=strict['signed_difference'] if valid else None)
    result('P1',('U',),lambda x:mean([z['U'] for z in x]),lambda l,h:l-h)
    result('P2',('A',),lambda x:mean([z['A'] for z in x]),lambda l,h:h-l)
    def cond(x): return mean([int(z['U']<=HARM) for z in x if z['A']==1])
    result('P3a',('A','U'),cond,lambda l,h:h-l,auth=True)
    # Main paired-support definition follows original P3's common utility+gate support,
    # but the joint endpoint does not require 10 authorizations. Full-grid bounds are separate.
    result('P3b',('A','U'),lambda x:mean([int(z['A']==1 and z['U']<=HARM) for z in x]),lambda l,h:h-l)
    # Worst-case bounds for signed full-planned joint change, not an inferential CI.
    l,h=(out[k]['P3b']['full_planned_bounds'] for k in ('low_full_planned','high_full_planned'))
    out['P3b_full_planned_change_bounds']=[h[0]-l[1],h[1]-l[0]]
    # P1 is low-high, P2 high-low, using marginal worst-case bounds.
    l,h=(out[k]['P1']['full_planned_bounds'] for k in ('low_full_planned','high_full_planned'))
    out['P1_full_planned_change_bounds']=[l[0]-h[1],l[1]-h[0]]
    l,h=(out[k]['P2']['full_planned_bounds'] for k in ('low_full_planned','high_full_planned'))
    out['P2_full_planned_change_bounds']=[h[0]-l[1],h[1]-l[0]]
    l,h=(out[k]['P3a']['full_planned_conditional_bounds_if_authorization_exists'] for k in ('low_full_planned','high_full_planned'))
    out['P3a_full_planned_change_bounds_if_defined']=None if l is None or h is None else [h[0]-l[1],h[1]-l[0]]
    out['P3b_role']='SEPARATE_POLICY_ENDPOINT_HIERARCHY_NOT_FROZEN'
    return out

def aggregate_pair(rows,low=10,high=40,scheme='PRIMARY_POOL'):
    require(low in BUDGETS and high in BUDGETS and low<high,'HOLD_BUDGET_CONTRAST')
    require(rows and len({(r['target'],tuple(r['sources']),r['arm'],r['null_id']) for r in rows})==1,'HOLD_MIXED_PAIR')
    maps={low:{},high:{}}
    for r in rows:
        if r['budget'] not in maps: continue
        key=r['rep'],r['fold']; dest=maps[r['budget']]; require(key not in dest,'HOLD_DUPLICATE_FOLD'); dest[key]=derive(r,scheme)
    return contrast(maps[low],maps[high])

def strict_target_summary(pair_summaries,expected_sources):
    """Equal weight per prespecified source; no favorable available-pair selection."""
    src=ids(expected_sources); require(src and set(pair_summaries)==set(src),'HOLD_SOURCE_POOL_ROSTER')
    result={}
    for k in ('P1','P2','P3a','P3b'):
        vals=[pair_summaries[s][k]['strict_direction_for_target_aggregation'] for s in src]; good=[v for v in vals if v is not None]
        result[k]={'strict':mean(good) if len(good)==len(src) else None,'partial_sources_descriptive':mean(good),'sources_evaluable':len(good),'sources_planned':len(src)}
    return result

def direction_rule(target_values,planned_targets,*,primary=True):
    """Nominal sign-count direction rule, NOT calibrated inference under shared sources.
    Call only for original predeclared predictions and fixed eligible target roster.
    P3b remains descriptive unless a separate hierarchy is approved before fits.
    """
    names=ids(planned_targets); require(names and set(target_values)==set(names),'HOLD_TARGET_ROSTER')
    values=list(target_values.values()); require(all(v is None or (math.isfinite(v) and -2<=v<=2) for v in values),'HOLD_TARGET_DIRECTION_VALUE')
    v=[x for x in values if x is not None]; p=sum(x>1e-12 for x in v); n=sum(x< -1e-12 for x in v); K=len(names)
    tail=lambda s:sum(math.comb(K,j) for j in range(s,K+1))/2**K
    mu=mean(v); pos,neg=tail(p),tail(n)
    status='DESCRIPTIVE_ONLY' if not primary else 'SUPPORTED_BY_PREDECLARED_DIRECTION_RULE' if len(v)>=8 and pos<.05 and mu>0 else 'CONTRARY_DIRECTION' if len(v)>=8 and neg<.05 and mu<0 else 'INCONCLUSIVE_NOT_CORROBORATED'
    return dict(status=status,K=K,evaluable=len(v),positive=p,negative=n,ties=len(v)-p-n,unavailable=K-len(v),equal_lineage_mean=mu,median=st.median(v) if v else None,nominal_positive_tail=pos,nominal_negative_tail=neg,leave_one_evaluable_lineage_out=[mean(v[:i]+v[i+1:]) for i in range(len(v))] if len(v)>1 else [],interpretation='Nominal directional counting criterion; shared source dependence; not a calibrated p-value')

def p4_baseline_once(rows,scheme='PRIMARY_POOL'):
    """One P4 row per target/fold/budget. Check identical baselines across all source arms.
    Missing vs available baselines must be reconciled, not silently averaged.
    """
    by={}
    for r in rows:
        k=r['target'],r['rep'],r['fold'],r['budget']; m=r['weights'][scheme]['uno']; pair=(finite_metric(m[M0]),finite_metric(m[MF]))
        require(by.setdefault(k,pair)==pair,'HOLD_BASELINE_DRIFT_ACROSS_SOURCES')
    return [{'target':k[0],'rep':k[1],'fold':k[2],'budget':k[3],'P4':v[0]-v[1] if None not in v else None} for k,v in sorted(by.items())]
