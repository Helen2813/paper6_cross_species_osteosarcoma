# R07 lines 9-12, 22, 28-29, 34, 138-173. Source SHA256 2d5772f04d0689840ad0d35d255e8e3bab4859a9aee4b78b7b61cff724c4ec9b
import json, hashlib
import numpy as np
from p6_clinical_core import Hold, require, readonly, array_hash, json_hash, derived_seed
from p6_clinical_models import Breslow, LAMBDAS, confidence_gate
from p6_reliability_paired_candidate import Config, Arm, fit_reliability, fit_transform, fit_arm, _choose, _score
ROOT=681773
ARMS=('STRUCTURAL_ALL','PAIRED_VARIABLE_ALL','TOP','BOTTOM','WEIGHTED')+tuple('RANDOM_%02d'%i for i in range(1,21))+tuple('SHUFFLE_%02d'%i for i in range(1,21))
DIRECTIONS=('ARRAY_TO_RNA','RNA_TO_ARRAY')
def seed(*x):return int.from_bytes(hashlib.sha256(json.dumps([ROOT,*x],separators=(',',':')).encode()).digest()[:8],'big')
def cache_partitions(a,b,g,names,inner,config):
    parts=[];indices=np.arange(len(names))
    for val in list(inner)+[[]]:
        tr=np.array([i not in set(val) for i in indices]);nn=tuple(n for n,k in zip(names,tr) if k)
        try:rel=fit_reliability(a[tr],b[tr],nn,nn,g,nn,config);hold=None
        except Hold as ex:rel=None;hold=str(ex)
        parts.append((tr,nn,rel,hold))
    return parts

def arm_for(part,g,name):
    tr,nn,rel,hold=part
    if name=='STRUCTURAL_ALL':return Arm(tuple(range(len(g))),readonly(np.ones(len(g)))),json_hash({'structural_genes':g,'training_ids':nn,'no_reliability_fit':True})
    require(rel is not None,hold or 'HOLD_RELIABILITY_UNAVAILABLE')
    require(name in rel.arm_table,'HOLD_ARM_NOT_SUPPORTED');return rel.arm_table[name],rel.sha256

def transforms(mat,g,parts,name):
    result=[]
    for part in parts:
        tr,_,_,_=part;arm,rel=arm_for(part,g,name);tf=fit_transform(mat[tr],g,arm)
        result.append((tr,tf,tf.apply(mat,g),rel))
    return result

def fit_modality(parts,t,e):
    scores=np.zeros(len(LAMBDAS));diags=[]
    for tr,tf,z,rh in parts[:-1]:
        require(e[tr].sum()>0 and e[~tr].sum()>0,'HOLD_INNER_EVENT_SUPPORT')
        training=Breslow(z[tr],t[tr],e[tr]);full=Breslow(z,t,e);fd=[]
        for j,lam in enumerate(LAMBDAS):
            beta,d=training.fit_ridge(lam);scores[j]+=full.ell_grad(beta)[0]-training.ell_grad(beta)[0];fd.append(d)
        diags.append(fd)
    lam=_choose(scores);tr,tf,z,rh=parts[-1];beta,d=Breslow(z,t,e).fit_ridge(lam)
    return {'tf':tf,'z':z,'beta':beta,'lambda':lam,'scores':scores.tolist(),'diagnostics':diags+[d],'inner_receipts':[{'reliability_hash':v[3],'transform_hash':v[1].sha256} for v in parts[:-1]],'final_reliability_hash':rh}

def fit_try(parts,t,e):
    try:return fit_modality(parts,t,e),None
    except Hold as ex:return None,str(ex)
