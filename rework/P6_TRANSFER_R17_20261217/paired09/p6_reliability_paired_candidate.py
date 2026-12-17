"""Additive, synthetic-tested candidate for a paired-platform survival experiment.
Not a real-data runner. All fit inputs MUST be the identical permitted paired donor
budget. No test input to any fit; no labels enter reliability feature selection.
This is not an independent source-target validation. Core r06/R09 remains unchanged.
"""
from dataclasses import dataclass
import numpy as np
from scipy.stats import rankdata
from p6_clinical_core import require, Hold, ids, matrix, outcomes, readonly, array_hash, json_hash, derived_seed, EPS
from p6_clinical_models import Breslow, LAMBDAS, confidence_gate

@dataclass(frozen=True)
class Config:
    k:int=1000
    controls:int=20
    root:int=681581
    min_pairs:int=6
    def check(self):
        require(type(self.k)==int and self.k>0 and type(self.controls)==int and self.controls>0 and self.min_pairs>=6,'HOLD_RELIABILITY_CONFIG')

@dataclass(frozen=True)
class Arm:
    indices:tuple
    weights:np.ndarray
    @property
    def sha256(self):return json_hash({'indices':self.indices,'weights':array_hash(self.weights)})

@dataclass(frozen=True)
class Reliability:
    genes:tuple
    train_ids:tuple
    rho:np.ndarray # excluded positions encoded as 0 only in storage; active mask is authoritative
    active:np.ndarray
    strata:tuple
    arm_table:dict
    pair_hashes:tuple
    @property
    def sha256(self):
        return json_hash({'genes':self.genes,'train_ids':self.train_ids,'rho':array_hash(self.rho),'active':array_hash(self.active),'strata':self.strata,'arms':{k:v.sha256 for k,v in sorted(self.arm_table.items())},'inputs':self.pair_hashes})

def paired_input(a,b,array_ids,rna_ids,gene_ids,allowed_ids):
    ai=ids(array_ids);bi=ids(rna_ids);allow=ids(allowed_ids);genes=ids(gene_ids)
    require(ai==bi==allow,'HOLD_PAIRED_TRAIN_ROSTER_ORDER')
    require(genes==tuple(sorted(genes)),'HOLD_CANONICAL_GENE_ORDER')
    a=matrix(a,len(genes));b=matrix(b,len(genes));require(a.shape==b.shape and len(a)==len(allow),'HOLD_PAIRED_SHAPE')
    return a,b,genes,allow

def _bin(v):
    # Quartiles of the training-only per-feature ranks; tied values receive midranks.
    return np.minimum(3,np.floor(4*(rankdata(v,method='average')-.5)/len(v)).astype(int))

def fit_reliability(a,b,array_ids,rna_ids,gene_ids,allowed_ids,config=Config()):
    config.check();a,b,g,names=paired_input(a,b,array_ids,rna_ids,gene_ids,allowed_ids)
    require(len(names)>=config.min_pairs,'HOLD_TOO_FEW_RELIABILITY_PAIRS')
    sda=a.std(axis=0);sdb=b.std(axis=0);active=(sda>EPS)&(sdb>EPS)
    ii=np.flatnonzero(active);require(len(ii)>0,'HOLD_NO_PAIRED_VARIABLE_GENES')
    r=rankdata(a[:,ii],axis=0,method='average');q=rankdata(b[:,ii],axis=0,method='average');r-=r.mean(axis=0);q-=q.mean(axis=0)
    denom=np.sqrt((r*r).sum(axis=0)*(q*q).sum(axis=0));require((denom>0).all(),'HOLD_CONSTANT_RANK')
    rho=np.zeros(len(g));rho[ii]=np.clip((r*q).sum(axis=0)/denom,-1,1)
    # Match controls on two coarse training-only characteristics, each averaged across
    # the platforms' within-feature percentile ranks. No outcome or test information.
    abundance=(rankdata(a[:,ii].mean(axis=0))+rankdata(b[:,ii].mean(axis=0)))/2
    variation=(rankdata(sda[ii])+rankdata(sdb[ii]))/2
    bins=_bin(abundance)*4+_bin(variation);strata=np.full(len(g),-1);strata[ii]=bins
    # Canonical ID tie-break, for both extremes; keep top/bottom disjoint even if all tied.
    order=sorted(ii.tolist(),key=lambda i:(rho[i],g[i]));enough=len(ii)>=2*config.k;top=tuple(sorted(order[-config.k:])) if enough else ();bottom=tuple(sorted(order[:config.k])) if enough else ();common=tuple(ii.tolist())
    def arm(ind,w=None):
        idx=tuple(ind);weights=np.ones(len(idx)) if w is None else np.asarray(w,dtype=float)
        require(len(idx)==len(set(idx)) and len(weights)==len(idx) and (weights>0).all() and np.isfinite(weights).all(),'HOLD_BAD_ARM')
        return Arm(idx,readonly(weights))
    arms={'STRUCTURAL_ALL':arm(range(len(g))),'PAIRED_VARIABLE_ALL':arm(common)}
    if enough:arms.update(TOP=arm(top),BOTTOM=arm(bottom))
    # Positive reliability only, no hard removal by an arbitrary negative cutoff; floor .25.
    w=.25+.75*np.maximum(rho[ii],0);w/=w.mean();arms['WEIGHTED']=arm(common,w)
    by={int(k):ii[bins==k] for k in sorted(set(bins.tolist()))};counts={k:sum(strata[i]==k for i in top) for k in by}
    for j in range(config.controls):
        rng=np.random.Generator(np.random.PCG64(derived_seed(config.root,'matched_random',j)))
        if enough:
            jj=sorted(int(i) for k,pool in by.items() for i in rng.choice(pool,size=counts[k],replace=False));arms['RANDOM_%02d'%(j+1)]=arm(jj)
        rng=np.random.Generator(np.random.PCG64(derived_seed(config.root,'weight_shuffle',j)));ww=w.copy()
        for k in by:
            loc=np.flatnonzero(bins==k);ww[loc]=w[loc][rng.permutation(len(loc))]
        arms['SHUFFLE_%02d'%(j+1)]=arm(common,ww)
    return Reliability(g,names,readonly(rho),readonly(active),tuple(int(k) for k in strata),arms,(array_hash(a),array_hash(b)))

@dataclass(frozen=True)
class Transform:
    genes:tuple
    arm:Arm
    mean:np.ndarray
    sd:np.ndarray
    active:np.ndarray
    @property
    def sha256(self):return json_hash({'genes':self.genes,'arm':self.arm.sha256,'mean':array_hash(self.mean),'sd':array_hash(self.sd),'active':array_hash(self.active)})
    def apply(self,x,genes):
        require(ids(genes)==self.genes,'HOLD_GENE_ORDER');x=matrix(x,len(self.genes))[:,self.arm.indices];z=np.zeros_like(x);ok=self.active
        z[:,ok]=(x[:,ok]-self.mean[ok])/self.sd[ok];z*=np.sqrt(self.arm.weights)[None,:];return matrix(z,len(self.arm.indices))

def fit_transform(x,g,arm):
    z=matrix(x,len(g))[:,arm.indices];mu=z.mean(axis=0);sd=z.std(axis=0);require(np.isfinite(mu).all() and np.isfinite(sd).all(),'HOLD_NONFINITE_MOMENTS');active=sd>EPS
    require(active.any(),'HOLD_ALL_CONSTANT')
    return Transform(tuple(g),arm,readonly(mu),readonly(sd),readonly(active))

def select_arm(a,b,g,names,arm_name,config):
    if arm_name=='STRUCTURAL_ALL':
        arm=Arm(tuple(range(len(g))),readonly(np.ones(len(g))));return arm,json_hash({'structural_genes':g,'training_ids':names,'no_reliability_fit':True})
    rel=fit_reliability(a,b,names,names,g,names,config);require(arm_name in rel.arm_table,'HOLD_ARM_NOT_SUPPORTED');return rel.arm_table[arm_name],rel.sha256

def _choose(scores):
    require(np.isfinite(scores).all(),'HOLD_TUNING_NONFINITE');return LAMBDAS[max(i for i,x in enumerate(scores) if max(scores)-x<=1e-10)]
def _score(z,beta):return np.einsum('ij,j->i',z,beta,optimize=False)

@dataclass(frozen=True)
class FittedArm:
    reliability_hash:str
    arm_name:str
    direction:str
    train_ids:tuple
    source_transform:Transform
    target_transform:Transform
    beta_source:np.ndarray
    beta_target:np.ndarray
    lambda_source:float
    lambda_target:float
    gate:dict
    cv_receipts:tuple
    outcome_hash:str
    null_index:object
    @property
    def sha256(self):
        return json_hash({'reliability':self.reliability_hash,'arm':self.arm_name,'direction':self.direction,'train':self.train_ids,'source_transform':self.source_transform.sha256,'target_transform':self.target_transform.sha256,'source_beta':array_hash(self.beta_source),'target_beta':array_hash(self.beta_target),'lambdas':[self.lambda_source,self.lambda_target],'gate':self.gate,'inner':self.cv_receipts,'outcomes':self.outcome_hash,'null':self.null_index})
    def predict_test(self,target_x,target_ids,genes):
        names=ids(target_ids);require(not set(names)&set(self.train_ids),'HOLD_TEST_TRAIN_OVERLAP');require(len(names)==len(target_x),'HOLD_TEST_ID_COUNT')
        z=self.target_transform.apply(target_x,genes);target=_score(z,self.beta_target);source=_score(z,self.beta_source)
        sign=1 if self.gate['forced']=='POS' else -1;forced=sign*source;gated=target.copy() if self.gate['action']=='M0' else source*(1 if self.gate['action']=='POS' else -1)
        return {'TARGET_TRAINED':target,'RAW_SOURCE':source,'FORCED_SIGN':forced,'GATED':gated}

def fit_arm(a,b,array_ids,rna_ids,time,event,gene_ids,allowed_ids,inner_validation,arm_name,direction,config=Config(),gate_seed=681582,null_index=None):
    """Tune ridge separately on source and target using common inner folds. Rebuild
    reliability, random controls and platform transforms in each inner training
    partition. Source coefficients are applied to the target's own training-derived
    standardized features. Single shared endpoint: both platforms' labels are the same.
    No claim of equivalence to the main r06 six-model MLP experiment.
    """
    a,b,g,names=paired_input(a,b,array_ids,rna_ids,gene_ids,allowed_ids);t,e=outcomes(time,event);require(len(t)==len(names),'HOLD_PAIRED_OUTCOME_COUNT')
    require(direction in ('ARRAY_TO_RNA','RNA_TO_ARRAY'),'HOLD_DIRECTION');s,x=(a,b) if direction=='ARRAY_TO_RNA' else (b,a)
    folds=tuple(ids(v) for v in inner_validation);require(len(folds)==3 and all(folds) and sorted(sum(folds,()))==sorted(names),'HOLD_INNER_PARTITION')
    ts,es=t,e
    if null_index is not None:
        require(type(null_index)==int and 0<=null_index<20,'HOLD_NULL_SOURCE_INDEX')
        p=np.random.Generator(np.random.PCG64(derived_seed(config.root,'null_source',null_index))).permutation(len(names));ts,es=t[p],e[p]
    scores=np.zeros((2,len(LAMBDAS)));receipts=[]
    for fold in folds:
        tr=np.array([n not in set(fold) for n in names]);nn=tuple(n for n,q in zip(names,tr) if q)
        arm,rhash=select_arm(a[tr],b[tr],g,nn,arm_name,config)
        transforms=[]
        for j,(mat,tt,ee) in enumerate(((s,ts,es),(x,t,e))):
            require(ee[tr].sum()>0 and ee[~tr].sum()>0,'HOLD_INNER_EVENT_SUPPORT')
            f=fit_transform(mat[tr],g,arm);z=f.apply(mat,g);train=Breslow(z[tr],tt[tr],ee[tr]);full=Breslow(z,tt,ee);transforms.append(f.sha256)
            for k,lam in enumerate(LAMBDAS):
                beta,_=train.fit_ridge(lam);scores[j,k]+=full.ell_grad(beta)[0]-train.ell_grad(beta)[0]
        receipts.append({'train_ids_hash':json_hash(nn),'reliability_hash':rhash,'arm_sha256':arm.sha256,'transforms':transforms})
    ls,lt=(_choose(v) for v in scores);arm,rhash=select_arm(a,b,g,names,arm_name,config);sf=fit_transform(s,g,arm);tf=fit_transform(x,g,arm);zs=sf.apply(s,g);zt=tf.apply(x,g)
    bs,_=Breslow(zs,ts,es).fit_ridge(ls);bt,_=Breslow(zt,t,e).fit_ridge(lt);gate=confidence_gate(t,e,_score(zt,bs),gate_seed)
    return FittedArm(rhash,arm_name,direction,names,sf,tf,bs,bt,ls,lt,gate,tuple(receipts),json_hash({'time':array_hash(t),'event':array_hash(e),'source_time':array_hash(ts),'source_event':array_hash(es)}),null_index)
