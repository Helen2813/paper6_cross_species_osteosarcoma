"""Mathematical candidate only. Requires evaluation-only data prepared at a locked horizon.
This is not the final evaluator, does not implement IPCW Uno C, and may never be
used to select or modify predictions. No implicit horizon restriction.
"""
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import brentq
from p6_clinical_core import outcomes, require, Hold, EPS


def calibration_slope(time,event,locked_lp,*,scale_kind):
    """Unpenalized univariate Cox Breslow slope, observed-information SE.
    time/event must be already prepared according to a separate approved evaluation
    horizon/censoring convention. Numerical root existence and information checks
    are not sufficient clinical precision/support criteria. No artificial ridge.
    """
    if scale_kind!='LOG_RELATIVE_HAZARD':
        return {'status':'NOT_EVALUABLE','reason':'UNJUSTIFIED_LOG_HAZARD_SCALE'}
    try:
        t,e=outcomes(time,event); lp=np.asarray(locked_lp,dtype=float)
        require(lp.shape==t.shape and np.isfinite(lp).all(),'HOLD_CALIBRATION_PREDICTION')
        E=int(e.sum()); sd=float(lp.std());
        if E<1 or not np.isfinite(sd) or sd<=EPS:
            return {'status':'NOT_EVALUABLE','reason':'NO_EVENTS_OR_CONSTANT_PI','n':len(t),'events':E}
        z=(lp-lp.mean())/sd
        tt,d=np.unique(t[e==1],return_counts=True); mask=t[None,:]>=tt[:,None]; sumz=float(z[e==1].sum())
        def stats(beta):
            eta=np.where(mask,beta*z[None,:],-np.inf); w=np.exp(eta-logsumexp(eta,axis=1)[:,None]); mean=w@z
            # centered risk-set variance, avoids cancellation near separation.
            var=np.sum(w*(z[None,:]-mean[:,None])**2,axis=1)
            return float(sumz-d@mean),float(d@var)
        # Bound search in standardized PI units. If finite root is not demonstrated,
        # report NOT_EVALUABLE rather than returning a boundary or penalized slope.
        bound=1.; found=False
        for _ in range(11):
            lo,hi=stats(-bound)[0],stats(bound)[0]
            if lo>1e-10 and hi< -1e-10: found=True; break
            bound*=2
        if not found: return {'status':'NOT_EVALUABLE','reason':'NO_FINITE_BRACKET_OR_SEPARATION','n':len(t),'events':E}
        beta=float(brentq(lambda q:stats(q)[0],-bound,bound,xtol=1e-12)); grad,info=stats(beta)
        require(np.isfinite(beta) and abs(grad)<=1e-7 and np.isfinite(info) and info>EPS,'HOLD_CALIBRATION_NUMERIC_SUPPORT')
        return {'status':'CANDIDATE_FINITE_SLOPE','slope':beta/sd,'se':1/(sd*np.sqrt(info)),
                'n':len(t),'events':E,'score_gradient':grad,'standardized_information':info,
                'tie_method':'BRESLOW','interpretation':'descriptive; clinical support thresholds and prediction lock still required'}
    except (Hold,ValueError,OverflowError,FloatingPointError) as exc:
        return {'status':'NOT_EVALUABLE','reason':str(exc)}
