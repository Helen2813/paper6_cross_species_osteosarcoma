#!/usr/bin/env python3
"""Paper 6 06B-SIM evaluation candidate; NOT an authorization for scientific fits.
Self-test uses only artificial arrays, not 05b or the scientific seed registry.
Reference: scikit-survival 0.23.1, concordance_index_ipcw (public API).
Primary horizon: target-training q80 event times, capped below max train time.
Train-only censoring KM, observed event time < tau, equal event/censor times
comparable, equal event/event times not comparable, score ties <= 1e-8.
No test-informed horizon reselection, no clipped IPCW weights, no silent exclusions.
IBS/calibration not implemented here: proposed deferred for orientation experiment.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
from pathlib import Path
import platform
import sys
from dataclasses import dataclass
import numpy as np

TOL = 1e-8
ORACLE_TIE = 1e-12
METHODS = ('M0_HIST_B0','M1_POS','M1_NEG','M1_TRAIN_SIGN',
           'M1_TRAIN_SIGN_ABSTAIN','M2_HIST_A1')
REF_VERSION = '0.23.1'
REPS = 500
BOOTSTRAPS = 5000


def require(ok, msg):
    if not bool(ok):
        raise ValueError(msg)


def survival(t, e):
    t, e = np.asarray(t, dtype=np.float64), np.asarray(e)
    require(t.ndim == e.ndim == 1 and len(t) == len(e) and len(t) >= 2,
            'INVALID_SURVIVAL_SHAPE')
    require(np.isfinite(t).all() and (t > 0).all() and np.isin(e, [0, 1]).all(),
            'INVALID_SURVIVAL_VALUES')
    return t, e.astype(bool)


def train_tau(t, e):
    t,e = survival(t,e)
    if e.sum() < 2:
        return None
    tau = float(min(np.quantile(t[e], .8, method='linear'),
                    np.nextafter(t.max(), -np.inf)))
    return tau if math.isfinite(tau) and tau > t.min() else None


def censor_km(t, e):
    """Reverse KM: at time ties remove failures before censoring risk denominator."""
    t,e = survival(t,e)
    unique = np.unique(t)
    g = 1.0
    values = []
    for u in unique:
        failures = np.count_nonzero((t == u) & e)
        cens = np.count_nonzero((t == u) & ~e)
        risk = np.count_nonzero(t >= u) - failures
        if cens:
            require(risk >= cens > 0, 'INVALID_CENSOR_RISK_SET')
            g *= 1.0 - cens / risk
        values.append(g)
    return unique, np.asarray(values, dtype=np.float64)


def km_at(grid, values, t):
    index = np.searchsorted(grid, t, side='right') - 1
    return np.where(index < 0, 1., values[np.maximum(index, 0)])


@dataclass(frozen=True)
class Support:
    status: str
    tau: float | None
    g_tau: float | None = None
    n_test: int = 0
    i: np.ndarray | None = None
    j: np.ndarray | None = None
    weights: np.ndarray | None = None


def evaluation_support(train_t, train_e, test_t, test_e):
    tr, er = survival(train_t, train_e)
    te, ee = survival(test_t, test_e)
    tau = train_tau(tr, er)
    if tau is None:
        return Support('NO_TRAIN_HORIZON', None, n_test=len(te))
    grid, g = censor_km(tr, er)
    g_tau = float(km_at(grid, g, tau))
    if not math.isfinite(g_tau) or g_tau <= 0:
        return Support('NONPOSITIVE_CENSOR_SUPPORT', tau, g_tau, len(te))
    # All test rows remain potential comparison subjects, even beyond tau.
    earlier = ee & (te < tau)
    comp = (te[:,None] < te[None,:]) | ((te[:,None] == te[None,:]) & ~ee[None,:])
    i,j = np.nonzero(earlier[:,None] & comp)
    if not len(i):
        return Support('NO_POSITIVE_WEIGHT_COMPARABLE_PAIRS', tau, g_tau, len(te))
    probs = km_at(grid, g, te[i])
    if not np.isfinite(probs).all() or (probs <= 0).any():
        return Support('NONPOSITIVE_CENSOR_SUPPORT', tau, g_tau, len(te))
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        weights = 1. / np.square(probs)
    if not np.isfinite(weights).all() or not math.isfinite(float(weights.sum())):
        return Support('NONFINITE_IPCW', tau, g_tau, len(te))
    return Support('PASS', tau, g_tau, len(te), i, j, weights)


def uno_on_support(s, risk):
    r = np.asarray(risk, dtype=np.float64)
    require(r.shape == (s.n_test,) and np.isfinite(r).all(), 'INVALID_RISK')
    if s.status != 'PASS':
        return None
    d = r[s.i] - r[s.j]
    credit = (d > TOL).astype(np.float64) + .5 * (np.abs(d) <= TOL)
    v = float(np.sum(credit * s.weights) / np.sum(s.weights))
    require(math.isfinite(v) and -1e-12 <= v <= 1+1e-12, 'INVALID_UNO_RESULT')
    return v


def evaluate_scores(train_t, train_e, test_t, test_e, predictions, sign, abstention):
    """Call only AFTER predictions/actions locked. No selection from test metrics."""
    require(set(predictions)==set(METHODS), 'METHOD_SET_MISMATCH')
    require(sign in ('POS','NEG') and abstention in ('POS','NEG','M0'), 'INVALID_ACTION')
    require(abstention=='M0' or abstention==sign, 'INCONSISTENT_ACTION')
    p = predictions
    require(np.array_equal(p['M1_NEG'], -np.asarray(p['M1_POS'])), 'NEGATION_MISMATCH')
    require(np.array_equal(p['M1_TRAIN_SIGN'],p['M1_'+sign]), 'SIGN_ACTION_MISMATCH')
    fallback = 'M0_HIST_B0' if abstention=='M0' else 'M1_'+abstention
    require(np.array_equal(p['M1_TRAIN_SIGN_ABSTAIN'],p[fallback]), 'ABSTENTION_MISMATCH')
    s = evaluation_support(train_t,train_e,test_t,test_e)
    values = {m:uno_on_support(s,p[m]) for m in METHODS}
    out = dict(status=s.status, tau=s.tau, g_tau=s.g_tau,
               eligible_pairs=0 if s.i is None else len(s.i), uno=values,
               sign=sign, abstention=abstention, fallback=(abstention=='M0'))
    if s.status!='PASS':
        out.update(oracle_pm=None, oracle_pm0=None, sign_regret=None,
                   abstention_regret=None, test_best_sign=None, sign_matches_test=None)
        return out
    pos,neg,m0=values['M1_POS'],values['M1_NEG'],values['M0_HIST_B0']
    require(abs(pos+neg-1.)<=1e-12, 'UNO_SIGN_SYMMETRY')
    pm=max(pos,neg); pm0=max(pos,neg,m0)
    best='TIE' if abs(pos-neg)<=ORACLE_TIE else ('POS' if pos>neg else 'NEG')
    out.update(oracle_pm=pm,oracle_pm0=pm0,
               sign_regret=pm-values['M1_TRAIN_SIGN'],
               abstention_regret=pm0-values['M1_TRAIN_SIGN_ABSTAIN'],
               test_best_sign=best,sign_matches_test=None if best=='TIE' else sign==best)
    return out


def seed_registry():
    rows=[]
    for i in range(12):
        for r in range(REPS):
            flat = i*REPS+r
            model = 1_300_000_000+flat*1000
            rows.append((i,r,1_200_000_000+i*10_000+r,model+20,model+100))
    all_seeds=[k for row in rows for k in row[2:]]
    require(len(rows)==6000 and len(set(all_seeds))==len(all_seeds),'SEED_COLLISION')
    return rows


def paired_summary(a, b, seed, expected=REPS):
    """Pair by locked registry before calling. None is an unavailable metric.
    Report conditional contrast, paired bootstrap CI and worst-case full-grid bounds.
    Missing outcomes cannot be made MAR by using complete pairs.
    """
    require(len(a)==len(b)==expected, 'PAIR_REGISTRY_LENGTH_MISMATCH')
    for v in list(a)+list(b):
        require(v is None or (math.isfinite(v) and 0<=v<=1), 'INVALID_METRIC_VALUE')
    pairs=np.array([x-y for x,y in zip(a,b) if x is not None and y is not None],dtype=np.float64)
    n=len(pairs); missing=expected-n
    result=dict(expected=expected,n_paired=n,n_unavailable=missing,
                full_grid_worst_case_mean_bounds=[float((pairs.sum()-missing)/expected),
                                                 float((pairs.sum()+missing)/expected)])
    if not n:
        return dict(result,mean=None,mc_se=None,bootstrap_ci95=None)
    result['mean']=float(pairs.mean())
    result['mc_se']=float(pairs.std(ddof=1)/np.sqrt(n)) if n>=2 else None
    if n<2:
        return dict(result,bootstrap_ci95=None)
    rng=np.random.Generator(np.random.PCG64(seed))
    means=np.empty(BOOTSTRAPS)
    for start in range(0,BOOTSTRAPS,250):
        size=min(250,BOOTSTRAPS-start)
        means[start:start+size]=pairs[rng.integers(0,n,size=(size,n))].mean(axis=1)
    result['bootstrap_ci95']=np.quantile(means,[.025,.975],method='linear').tolist()
    return result


def metric_fixture_tests(use_reference):
    counts={'analytic':0,'reference':0,'registry_analysis':0}
    def check(ok,name,group='analytic'):
        require(ok,name); counts[group]+=1
    def calc(tr,er,te,ee,r):
        s=evaluation_support(tr,er,te,ee)
        return s,uno_on_support(s,r)
    # Hand-computed example: G(1)=1, G(3)=3/4; weights 1 and 16/9.
    tr=[1.,2.,3.,4.,5.]; er=[1,0,1,1,1]
    te=[1.,3.,6.]; ee=[1,1,0]; r=[3.,1.,2.]
    s,c=calc(tr,er,te,ee,r)
    check(s.status=='PASS' and abs(s.tau-4.4)<1e-12,'TAU')
    check(abs(s.g_tau-.75)<1e-12,'KM_AT_TAU')
    check(abs(c-2/(2+16/9))<1e-12,'HAND_WEIGHTED_CONCORDANCE')
    check(abs(uno_on_support(s,-np.array(r))+c-1)<1e-12,'SIGN_SYMMETRY')
    check(uno_on_support(s,[3,2,1])==1.,'PERFECT_CONCORDANCE')
    check(uno_on_support(s,[1,1,1])==.5,'TIED_RISK')
    check(abs(uno_on_support(s,[1e-10,0,0])-.5)<1e-12,'NEAR_TIED_RISK')
    # Equal-time failure/censor pairs comparable, failure/failure pairs not.
    s2,c2=calc([1,2,3,4],[1,1,1,1],[1,1,1,5],[1,1,0,0],[2,3,1,0])
    check(len(s2.i)==4 and c2==1.,'TIME_TIES')
    # Reverse KM at simultaneous observed event and censoring: 1/(4-1).
    g,v=censor_km([1,1,2,3],[1,0,1,1])
    check(abs(v[0]-2/3)<1e-12,'REVERSE_KM_TIES')
    # Exactly tau: event excluded; beyond tau remains comparator.
    te3=[.5,s.tau,10]; ee3=[1,1,0]; s3,c3=calc(tr,er,te3,ee3,[3,1,2])
    check(len(s3.i)==2 and c3==1.,'TAU_STRICT_BOUNDARY')
    # Test changes never change the training-defined horizon.
    check(s3.tau==s.tau,'TEST_INDEPENDENT_TAU')
    check(calc(tr,er,[1,2],[0,1],[1,2])[0].status=='NO_POSITIVE_WEIGHT_COMPARABLE_PAIRS','NO_COMPARABLE')
    check(calc(tr,er,[9,10],[1,0],[1,0])[0].status=='NO_POSITIVE_WEIGHT_COMPARABLE_PAIRS','NO_EVENTS_BEFORE_TAU')
    check(calc([1,2,3],[0,0,1],te,ee,r)[0].status=='NO_TRAIN_HORIZON','NO_TRAIN_HORIZON')
    # Negative/NaN times, nonbinary events and nonfinite risk are errors, not missing support.
    for bad in [lambda:calc([0,2],[1,1],te,ee,r),lambda:calc(tr,er,te,[1,2,0],r),lambda:uno_on_support(s,[1,np.nan,3])]:
        try: bad()
        except ValueError: counts['analytic']+=1
        else: raise AssertionError('INVALID_INPUT_NOT_REJECTED')
    rr=np.array(r); base=np.array([3.,2.,1.])
    preds=dict(zip(METHODS,[base,rr,-rr,-rr,base,rr]))
    o=evaluate_scores(tr,er,te,ee,preds,'NEG','M0')
    check(abs(o['oracle_pm']-max(c,1-c))<1e-12 and o['oracle_pm0']==1. and o['abstention_regret']==0.,'ORACLE_ENVELOPES')
    rows=seed_registry(); check(len(rows)==6000,'REGISTRY_SIZE','registry_analysis')
    check(rows[0]==(0,0,1200000000,1300000020,1300000100) and rows[-1]==(11,499,1200110499,1305999020,1305999100),'REGISTRY_BOUNDARIES','registry_analysis')
    result=paired_summary([.7,.8,None],[.6,.7,.5],1400000000,expected=3)
    check(result['n_paired']==2 and result['n_unavailable']==1 and abs(result['mean']-.1)<1e-12,'PAIRED_DENOMINATOR','registry_analysis')
    check(np.allclose(result['full_grid_worst_case_mean_bounds'],[-.8/3,1.2/3]),'MISSING_BOUNDS','registry_analysis')
    check(result==paired_summary([.7,.8,None],[.6,.7,.5],1400000000,expected=3),'BOOTSTRAP_REPLAY','registry_analysis')
    check(paired_summary([None],[.5],1400000000,expected=1)['mean'] is None,'EMPTY_PAIRS','registry_analysis')
    if use_reference:
        from sksurv.metrics import concordance_index_ipcw
        from sksurv.util import Surv
        require(metadata.version('scikit-survival')==REF_VERSION,'REFERENCE_VERSION_MISMATCH')
        # Fixed hand-built cases, plus random toy fixtures; no 05b or scientific seeds.
        cases=[(tr,er,te,ee,r), (tr,er,te,ee,-rr),
               ([1,2,3,4],[1,1,1,1],[1,1,1,5],[1,1,0,0],[2,3,1,0]),
               ([1,1,2,3,4],[1,0,1,1,0],[1,2,6],[1,1,0],[2,0,1]),
               (tr,er,te3,ee3,[3,1,2]),(tr,er,te,ee,[1,1,1])]
        rng=np.random.Generator(np.random.PCG64(1600000000))
        for k in range(64):
            t=rng.integers(1,20,size=24).astype(float); e=rng.integers(0,2,size=24); e[:2]=1
            tt=rng.integers(1,26,size=32).astype(float); ee_=rng.integers(0,2,size=32); ee_[0]=1
            risks=rng.normal(size=32) if k%2 else rng.integers(-2,3,size=32).astype(float)
            cases.append((t,e,tt,ee_,risks))
        for k,(t,e,tt,ee_,risks) in enumerate(cases):
            su,our=calc(t,e,tt,ee_,risks)
            require(su.status=='PASS','UNSUPPORTED_REFERENCE_FIXTURE_'+str(k))
            ref=float(concordance_index_ipcw(Surv.from_arrays(np.asarray(e,dtype=bool),np.asarray(t,dtype=float)),Surv.from_arrays(np.asarray(ee_,dtype=bool),np.asarray(tt,dtype=float)),np.asarray(risks,dtype=float),tau=su.tau,tied_tol=TOL)[0])
            check(math.isfinite(ref) and abs(our-ref)<=1e-12,'REFERENCE_MISMATCH_'+str(k),'reference')
    return counts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-only',action='store_true',help='Run independent analytic tests without external library; does not clear reference gate')
    args=parser.parse_args()
    try:
        counts=metric_fixture_tests(not args.local_only)
        print(json.dumps(dict(stage='EVALUATION_TECHNICAL_ONLY', scientific_seed_count_used=0,
               generated_model_metrics_opened=False, status='PASS_LOCAL_ANALYTIC_ONLY_HOLD_REFERENCE' if args.local_only else 'PASS_06B_SIM_EVAL_REFERENCE_TECHNICAL_ONLY_HOLD_SCIENTIFIC_FITS',
               counts=counts, python=sys.version, platform=platform.platform(),numpy=np.__version__,
               reference=None if args.local_only else metadata.version('scikit-survival'),
               script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
        return 0
    except Exception as exc:
        print('HOLD_06B_SIM_EVAL_REFERENCE:',repr(exc),file=sys.stderr)
        return 1

if __name__=='__main__':
    raise SystemExit(main())
