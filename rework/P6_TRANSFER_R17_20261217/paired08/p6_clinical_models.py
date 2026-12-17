"""Proposed r06 model components. Synthetic-only tests; not a scientific runner.
All fitting interfaces receive the permitted training subset only. Evaluation is separate.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import warnings
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize, brentq
from p6_clinical_core import (Hold, require, ids, matrix, outcomes, readonly, json_hash,
    array_hash, fit_hallmark, seed_rng, EPS)

LAMBDAS=(.001,.01,.1,1.,10.,100.)
FIXED_LAMBDA=.04

class Breslow:
    """Event-normalized ridge loss, explicit tied risk sets; no clipping in ridge."""
    def __init__(self,x,time,event):
        self.x=matrix(x); self.t,self.e=outcomes(time,event)
        require(len(self.x)==len(self.t),'HOLD_COX_SHAPE')
        ev=self.e==1; self.E=int(ev.sum()); require(self.E>0,'HOLD_COX_NO_EVENTS')
        tt,self.d=np.unique(self.t[ev],return_counts=True)
        self.mask=self.t[None,:]>=tt[:,None]
        self.sumx=self.x[ev].sum(axis=0)
    def ell_grad(self,beta):
        b=np.asarray(beta,dtype=float)
        require(b.shape==(self.x.shape[1],) and np.isfinite(b).all(),'HOLD_COX_BETA')
        eta=self.x@b
        require(np.isfinite(eta).all(),'HOLD_COX_NONFINITE_ETA')
        risk=np.where(self.mask,eta[None,:],-np.inf)
        lse=logsumexp(risk,axis=1); w=np.exp(risk-lse[:,None])
        ell=float(self.sumx@b-self.d@lse); grad=self.sumx-(self.d@w)@self.x
        require(np.isfinite(ell) and np.isfinite(grad).all(),'HOLD_COX_NONFINITE_LIKELIHOOD')
        return ell,grad
    def objective(self,beta,lam):
        require(np.isfinite(lam) and lam>=0,'HOLD_COX_LAMBDA')
        ell,g=self.ell_grad(beta)
        return -ell/self.E+lam*float(beta@beta)/2,-g/self.E+lam*beta
    def fit_ridge(self,lam):
        require(lam>0,'HOLD_RIDGE_REQUIRES_PENALTY')
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            opt=minimize(self.objective,np.zeros(self.x.shape[1]),args=(lam,),jac=True,method='L-BFGS-B',
                         options={'maxiter':2000,'gtol':1e-8,'ftol':1e-12})
            value,g=self.objective(opt.x,lam); inf=float(np.max(np.abs(g)))
        diag={'success':bool(opt.success),'iterations':int(opt.nit),'grad_inf':inf,'objective':float(value),
              'message':str(opt.message),'warnings':[str(a.message) for a in w]}
        require(opt.success and np.isfinite(opt.x).all() and np.isfinite(value) and np.isfinite(inf) and inf<=1e-5,
                'HOLD_RIDGE_SOLVER:'+str(diag))
        return readonly(opt.x),diag

@dataclass(frozen=True)
class Baselines:
    transform: object
    beta_tuned: np.ndarray
    beta_fixed: np.ndarray
    lam: float
    cv_scores: tuple
    inner_transform_hashes: tuple
    inner_diagnostics: tuple
    final_diagnostics: tuple
    training_outcome_sha256: str
    @property
    def sha256(self):
        return json_hash({'transform':self.transform.sha256,'beta_tuned':array_hash(self.beta_tuned),
            'beta_fixed':array_hash(self.beta_fixed),'lambda':self.lam,'scores':self.cv_scores,
            'inner_transforms':self.inner_transform_hashes,'outcome':self.training_outcome_sha256})
    def predict(self,x,gene_ids):
        z=self.transform.transform(x,gene_ids)
        # explicit row-local dot, independent of other prediction rows
        return {'CLIN_M0_TUNED_RIDGE':np.einsum('ij,j->i',z,self.beta_tuned,optimize=False),
                'CLIN_M0_FIXED_RIDGE':np.einsum('ij,j->i',z,self.beta_fixed,optimize=False)}


def fit_baselines(x_train,time,event,train_ids,gene_ids,spec,mapping_sha256,inner_validation):
    """r06 §6. Inner training-local Hallmark; full-budget minus inner-training ell.
    Fails the complete tuned fit on any failed lambda/inner fold; no alternative seeds.
    """
    names=ids(train_ids); x=matrix(x_train,len(spec.genes)); t,e=outcomes(time,event)
    require(len(names)==len(x)==len(t),'HOLD_BUDGET_SHAPE')
    folds=tuple(ids(f) for f in inner_validation)
    require(len(folds)==3 and all(folds) and len(set(sum(folds,())))==len(names)
            and set(sum(folds,()))==set(names) and sum(map(len,folds))==len(names),'HOLD_INNER_PARTITION')
    scores=np.zeros(len(LAMBDAS)); tfhash=[]; diagnostics=[]
    for fold in folds:
        valid=set(fold); tr=np.array([n not in valid for n in names],dtype=bool)
        require(np.any(e[tr]==1) and np.any(e[~tr]==1),'HOLD_INNER_EVENT_SUPPORT')
        trans=fit_hallmark(x[tr],[n for n,k in zip(names,tr) if k],gene_ids,spec,mapping_sha256)
        z=trans.transform(x,gene_ids) # entire permitted budget, inner transform fixed
        a=Breslow(z[tr],t[tr],e[tr]); full=Breslow(z,t,e)
        tfhash.append(trans.sha256); fold_diag=[]
        for j,lam in enumerate(LAMBDAS):
            beta,diag=a.fit_ridge(lam)
            scores[j]+=full.ell_grad(beta)[0]-a.ell_grad(beta)[0]; fold_diag.append(diag)
        diagnostics.append(tuple(fold_diag))
    scores/=e.sum(); require(np.isfinite(scores).all(),'HOLD_CV_NONFINITE')
    j=max(i for i,v in enumerate(scores) if max(scores)-v<=1e-10)
    trans=fit_hallmark(x,names,gene_ids,spec,mapping_sha256)
    z=trans.transform(x,gene_ids); a=Breslow(z,t,e)
    beta,diag=a.fit_ridge(LAMBDAS[j]); fixed,fd=a.fit_ridge(FIXED_LAMBDA)
    return Baselines(trans,beta,fixed,LAMBDAS[j],tuple(float(v) for v in scores),tuple(tfhash),tuple(diagnostics),
                     (diag,fd),json_hash({'t':array_hash(t),'e':array_hash(e)}))


def strict_train_c(time,event,risk):
    """Strict earlier event vs strictly later time; not Uno evaluation."""
    t,e=outcomes(time,event); s=np.asarray(risk,dtype=float)
    require(s.shape==t.shape and np.isfinite(s).all(),'HOLD_RISK')
    n=0; wins=0.; tie_tol=1e-8
    for i in np.flatnonzero(e):
        d=s[i]-s[t>t[i]]; n+=len(d)
        wins+=np.count_nonzero(d>tie_tol)+.5*np.count_nonzero(np.abs(d)<=tie_tol)
    return (wins/n if n else None),n


def confidence_gate(time,event,risk,seed):
    """Historical 06B score permutation, proposed r06 clinical adoption; 999 fixed permutations."""
    t,e=outcomes(time,event); z=np.asarray(risk,dtype=float); rng=seed_rng(seed)
    c,n=strict_train_c(t,e,z); sd=float(z.std())
    forced='POS' if c is None or c>=.5 else 'NEG'
    base={'training_C':c,'comparable_pairs':n,'forced':forced,'seed':seed,'nperm':999}
    if c is None or c==.5 or sd<=EPS:
        return dict(base,action='M0',reason='UNINFORMATIVE',p=None,U=None)
    z=(z-z.mean())/sd; w=e.astype(float)
    for tt,d in zip(*np.unique(t[e==1],return_counts=True)):
        mask=t>=tt; w[mask]-=d/mask.sum()
    u=float(w@z)
    require(np.isfinite(u),'HOLD_GATE_SCORE')
    count=sum(abs(float(w@rng.permutation(z)))>=abs(u)-1e-12 for _ in range(999)); p=(1+count)/1000
    if abs(u)<=EPS or ((u>0)!=(forced=='POS')): action,reason='M0','DIRECTION_DISAGREEMENT'
    elif p>.05: action,reason='M0','INSUFFICIENT_SIGN_EVIDENCE'
    else: action,reason=forced,'TRANSFER'
    return dict(base,action=action,reason=reason,p=p,U=u)


def torch_breslow_loss(risk,time,event):
    """MLP event-normalized Breslow, tied times share risk denominator; clipping ±30 as r06."""
    import torch
    t,e=outcomes(time,event)
    require(risk.ndim==1 and len(risk)==len(t) and e.sum()>0,'HOLD_MLP_OUTCOME_SUPPORT')
    et=torch.as_tensor(e==1,dtype=torch.bool,device=risk.device)
    tt,d=np.unique(t[e==1],return_counts=True)
    mask=torch.as_tensor(t[None,:]>=tt[:,None],dtype=torch.bool,device=risk.device)
    counts=torch.as_tensor(d,dtype=risk.dtype,device=risk.device)
    eta=torch.clamp(risk,-30.,30.)
    lse=torch.logsumexp(eta[None,:].expand(len(tt),-1).masked_fill(~mask,-float('inf')),dim=1)
    return -(eta[et].sum()-(counts*lse).sum())/int(e.sum())


def mlp_score(z,weights,inactive):
    """Frozen float32 CPU score, row-local inference; independent of prediction batch."""
    z=matrix(z,50).astype(np.float32); z[:,inactive]=0
    w1,b1,w2,b2,head=weights
    h1=np.tanh(np.einsum('ij,jk->ik',z,w1,optimize=False)+b1)
    h2=np.tanh(np.einsum('ij,jk->ik',h1,w2,optimize=False)+b2)
    out=np.einsum('ij,j->i',h2,head,optimize=False)
    require(np.isfinite(out).all(),'HOLD_MLP_PREDICTION')
    return out.astype(float)

@dataclass(frozen=True)
class FrozenSource:
    transform: object
    weights: tuple
    mu: float
    sd: float
    seed: int
    training_outcome_sha256: str
    training_diagnostics: dict
    @property
    def sha256(self):
        return json_hash({'transform':self.transform.sha256,'weights':[array_hash(x) for x in self.weights],
            'mu':self.mu,'sd':self.sd,'seed':self.seed,'outcomes':self.training_outcome_sha256})
    def contribution(self,z,target_spec):
        require(target_spec.sha256==self.transform.spec.sha256,'HOLD_SOURCE_TARGET_HALLMARK_SPEC')
        return (mlp_score(z,self.weights,self.transform.inactive)-self.mu)/self.sd


def fit_source(x,time,event,row_ids,gene_ids,spec,mapping_sha256,seed):
    """r06 source-only fixed MLP; separate candidate from the historic continuous-time objective.
    Uses torch CPU float32, historical normal/√fan-in init, 120 fixed epochs, no target arguments.
    """
    import torch
    seed_rng(seed); t,e=outcomes(time,event)
    require(e.sum()>0,'HOLD_SOURCE_NO_EVENTS')
    tf=fit_hallmark(x,row_ids,gene_ids,spec,mapping_sha256)
    z=tf.transform(x,gene_ids); require(len(z)==len(t),'HOLD_SOURCE_SHAPE')
    X=torch.as_tensor(z,dtype=torch.float32,device='cpu')
    gen=torch.Generator(device='cpu'); gen.manual_seed(seed)
    P=torch.nn.Parameter
    w1=P(torch.randn((50,32),generator=gen,dtype=torch.float32)/math.sqrt(50)); b1=P(torch.zeros(32,dtype=torch.float32))
    w2=P(torch.randn((32,16),generator=gen,dtype=torch.float32)/math.sqrt(32)); b2=P(torch.zeros(16,dtype=torch.float32))
    head=P(torch.randn(16,generator=gen,dtype=torch.float32)/math.sqrt(16))
    weights=(w1,b1,w2,b2,head); opt=torch.optim.Adam(weights,lr=.010,weight_decay=1e-4)
    losses=[]; maxnorm=0.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        for _ in range(120):
            opt.zero_grad(set_to_none=True)
            risk=torch.tanh(torch.tanh(X@w1+b1)@w2+b2)@head
            loss=torch_breslow_loss(risk,t,e)
            require(bool(torch.isfinite(loss)),'HOLD_MLP_LOSS')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(weights,5.,error_if_nonfinite=True)
            maxnorm=max(maxnorm,float(norm)); losses.append(float(loss.detach()))
            opt.step(); require(all(bool(torch.isfinite(v).all()) for v in weights),'HOLD_MLP_PARAMETERS')
    ww=tuple(readonly(v.detach().cpu().numpy()) for v in weights)
    risk=mlp_score(z,ww,tf.inactive); mu=float(risk.mean()); sd=float(risk.std())
    require(np.isfinite(mu) and np.isfinite(sd) and sd>EPS,'HOLD_SOURCE_SCORE_SCALE')
    return FrozenSource(tf,ww,mu,sd,seed,json_hash({'t':array_hash(t),'e':array_hash(e)}),
        {'epochs':120,'losses':losses,'maximum_preclip_gradient_norm':maxnorm,'warnings':[str(v.message) for v in w],
         'score_backend':'float32 numpy row-local inference; torch CPU float32 training'})

@dataclass(frozen=True)
class TransferDecision:
    baseline: Baselines
    sources: tuple
    source_hashes: tuple
    gate: dict
    @property
    def sha256(self):
        return json_hash({'baseline':self.baseline.sha256,'sources':self.source_hashes,'gate':self.gate})
    def predict(self,x,gene_ids):
        require(tuple(s.sha256 for s in self.sources)==self.source_hashes,'HOLD_SOURCE_CHANGED')
        z=self.baseline.transform.transform(x,gene_ids)
        s=np.mean([a.contribution(z,self.baseline.transform.spec) for a in self.sources],axis=0)
        p=self.baseline.predict(x,gene_ids); p['CLIN_M1_POS']=s; p['CLIN_M1_NEG']=-s
        p['CLIN_M1_TRAIN_SIGN']=s if self.gate['forced']=='POS' else -s
        action=self.gate['action']; p['CLIN_M1_CONFIDENCE_GATE']=(p['CLIN_M0_TUNED_RIDGE'] if action=='M0' else s if action=='POS' else -s)
        require(all(np.isfinite(v).all() for v in p.values()),'HOLD_PREDICTION_NONFINITE')
        return p


def fit_transfer_decision(baseline,sources,x_train,time,event,train_ids,gene_ids,gate_seed):
    """Separate gate per prespecified source or full equal-weight ensemble. No automatic source removal.
    Call only after external pair/lineage registry approval; the object cannot prove identities itself.
    """
    src=tuple(sources); require(bool(src),'HOLD_NO_SOURCE')
    x=matrix(x_train,len(gene_ids)); t,e=outcomes(time,event)
    require(json_hash(ids(train_ids))==baseline.transform.train_ids_sha256 and array_hash(x)==baseline.transform.train_x_sha256,
            'HOLD_GATE_BUDGET_BINDING')
    require(json_hash({'t':array_hash(t),'e':array_hash(e)})==baseline.training_outcome_sha256,'HOLD_GATE_OUTCOME_BINDING')
    z=baseline.transform.transform(x,gene_ids)
    hashes=tuple(a.sha256 for a in src); require(len(hashes)==len(set(hashes)),'HOLD_REPEATED_SOURCE')
    score=np.mean([a.contribution(z,baseline.transform.spec) for a in src],axis=0)
    decision=confidence_gate(t,e,score,gate_seed)
    require(tuple(a.sha256 for a in src)==hashes,'HOLD_SOURCE_CHANGED')
    return TransferDecision(baseline,src,hashes,decision)
