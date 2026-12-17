"""R13 synthetic candidate. The training API accepts only the allocated rows."""
import numpy as np
import cached07 as r
from p6_clinical_core import ids, outcomes, require, Hold, json_hash, array_hash, derived_seed
from p6_reliability_paired_candidate import paired_input

def prepare(a,b,an,bn,yn,t,e,g,h,plan,key):
    require(not plan['reasons'] and bool(key),'HOLD_PLAN')
    tr,te=ids(plan['train']),ids(plan['test'])
    require(te and not set(tr).intersection(te),'HOLD_SPLIT')
    require(ids(g)==ids(h) and ids(yn)==tr,'HOLD_BINDING')
    a,b,g,n=paired_input(a,b,an,bn,g,tr)
    t,e=outcomes(t,e)
    require(len(t)==len(n) and sum(e)==plan['train_events'] and
            len(e)-sum(e)==plan['train_censors'] and
            (plan['budget']=='FULL_POOL' or sum(e)==plan['budget']),'HOLD_BUDGET')
    inner=[ids(v) for v in plan['inner_validation']]
    require(len(inner)==3 and all(inner) and sorted(sum(inner,()))==sorted(n),'HOLD_INNER')
    conf=r.Config(root=r.seed('controls',key))
    parts=r.cache_partitions(a,b,g,n,[[n.index(x) for x in v] for v in inner],conf)
    return (a,b),g,n,te,t,e,parts,conf

def audit(rel):
    if rel is None:return {'status':'NO_RELIABILITY'}
    arms=rel.arm_table
    w=arms['WEIGHTED'].weights
    top=set(arms['TOP'].indices) if 'TOP' in arms else None
    return dict(binding=rel.sha256,active=int(rel.active.sum()),
        overlap=[len(top.intersection(arms['RANDOM_%02d'%j].indices)) for j in range(1,21)] if top else None,
        unchanged=[int(sum(w==arms['SHUFFLE_%02d'%j].weights)) for j in range(1,21)])

def train(batch,arms=r.ARMS,nulls=range(20)):
    mats,g,n,te,t,e,parts,conf=batch
    require(set(arms)<=set(r.ARMS) and (not nulls or 'WEIGHTED' in arms),'HOLD_ARM')
    for arm in arms:
        transforms=[]
        for x in mats:
            try:transforms.append((r.transforms(x,g,parts,arm),None))
            except Hold as exc:transforms.append((None,str(exc)))
        def fit(i,p):
            z,err=transforms[i]
            return r.fit_try(z,t[p],e[p]) if z else (None,err)
        orig=[fit(i,slice(None)) for i in range(2)]
        for j in [None]+(list(nulls) if arm=='WEIGHTED' else []):
            p=np.arange(len(n))
            if j is not None:
                require(type(j)==int and 0<=j<20,'HOLD_NULL')
                p=np.random.Generator(np.random.PCG64(derived_seed(conf.root,'null_source',j))).permutation(len(n))
            for i,d in enumerate(r.DIRECTIONS):
                src,se=orig[i] if j is None else fit(i,p)
                tgt,err=orig[1-i]
                z,ze=transforms[1-i]
                yield dict(direction=d,arm=arm,null=j,source=src,target=tgt,
                           source_error=se,target_error=err,transform_error=ze,
                           tf=z[-1][1] if z else None,test=te,train=n,
                           permutation=json_hash(p.tolist()),fixed=int(sum(p==np.arange(len(n)))))

def predict(model,target_x,target_ids,genes):
    require(ids(target_ids)==model['test'] and len(target_x)==len(target_ids),'HOLD_TEST')
    if model['tf'] is None:return {}
    z=model['tf'].apply(target_x,genes)
    result={}
    for label,role in [('RAW_SOURCE','source'),('TARGET_TRAINED','target')]:
        fit=model[role]
        if fit is not None:
            score=r._score(z,fit['beta'])
            require(np.isfinite(score).all(),'HOLD_SCORE')
            result[label]=score
    return result
