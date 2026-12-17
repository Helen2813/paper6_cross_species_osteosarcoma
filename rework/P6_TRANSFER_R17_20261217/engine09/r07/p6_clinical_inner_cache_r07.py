"""R07: block-local, training-only replay of shared inner ridge fits.
No global cache, disk cache, held-out outcomes, or reuse across folds/budgets.
Legacy R04 capture remains unchanged as an independent equivalence comparator.
"""
from dataclasses import dataclass
from copy import deepcopy
import numpy as np
import p6_clinical_core as c
import p6_clinical_inner_source_candidate as I
import p6_clinical_prediction_lock_candidate as L
from p6_clinical_models import Breslow, LAMBDAS, FIXED_LAMBDA, confidence_gate

KEYS=('target','rep','fold','budget','test_ids','pool_ids','budget_ids')

def block_key(task):
    # Full target roster and row order bind the cache. Task outcomes digest is not
    # a learner input; it covers the held-out outcomes, which must not influence fits.
    return c.json_hash({k:task[k] for k in KEYS})

@dataclass(frozen=True)
class Fold:
    tr: tuple
    va: tuple
    tf_hash: str
    spec: object
    z: np.ndarray
    zv: np.ndarray
    t: np.ndarray
    e: np.ndarray
    beta: np.ndarray
    fixed: np.ndarray
    p0: np.ndarray
    pf: np.ndarray
    diag: tuple
    inactive: tuple
    seed: int
    @property
    def sha256(self):
        return c.json_hash({'tr':self.tr,'va':self.va,'tf':self.tf_hash,'spec':self.spec.sha256,
            'arrays':[c.array_hash(a) for a in (self.z,self.zv,self.t,self.e,self.beta,self.fixed,self.p0,self.pf)],
            'diag':self.diag,'inactive':self.inactive,'seed':self.seed})

@dataclass(frozen=True)
class Prepared:
    key: str
    baseline_sha: str
    registry_sha: str
    gate_seed: int
    lam: float
    cv: float
    expected: float
    folds: tuple
    binding: str
    @property
    def sha256(self):
        return c.json_hash({'key':self.key,'baseline':self.baseline_sha,'registry':self.registry_sha,
            'gate_seed':self.gate_seed,'lam':self.lam,'cv':self.cv,'expected':self.expected,
            'folds':[f.sha256 for f in self.folds]})


def prepare(task,baseline,cohort,registry,x,time,event,row_ids,gene_ids):
    """Prepare only after validating the exact budget; no source or test values."""
    names=c.ids(row_ids);t,e=c.outcomes(time,event);b=baseline
    row=c.validate_budget_binding(cohort,registry,task['rep'],task['fold'],task['budget'],names,e)
    c.require(cohort.name==task['target'] and list(row['training'])==list(task['budget_ids']) and
        list(row['pool'])==list(task['pool_ids']) and list(row['test'])==list(task['test_ids']),'HOLD_INNER_TASK_REGISTRY')
    x=c.matrix(x,len(gene_ids));c.require(len(x)==len(t)==len(names),'HOLD_INNER_BUDGET_SHAPE')
    c.require(c.json_hash(names)==b.transform.train_ids_sha256 and c.array_hash(x)==b.transform.train_x_sha256 and
        c.json_hash({'t':c.array_hash(t),'e':c.array_hash(e)})==b.training_outcome_sha256,'HOLD_INNER_BUDGET_BINDING')
    c.require(b.lam in LAMBDAS,'HOLD_INNER_INPUT')
    fs=[];cvsum=0.
    for k,va in enumerate(row['inner_validation']):
        mask=np.array([n not in set(va) for n in names]);tr=tuple(n for n,m in zip(names,mask) if m);vn=tuple(n for n,m in zip(names,mask) if not m)
        c.require(not set(tr)&set(vn),'HOLD_INNER_ID_OVERLAP')
        tf=c.fit_hallmark(x[mask],tr,gene_ids,b.transform.spec,b.transform.mapping_sha256)
        z=tf.transform(x[mask],gene_ids);zv=tf.transform(x[~mask],gene_ids)
        model=Breslow(z,t[mask],e[mask]);beta,d=model.fit_ridge(b.lam);fixed,fd=model.fit_ridge(FIXED_LAMBDA)
        c.require(tf.sha256==b.inner_transform_hashes[k],'HOLD_INNER_TRANSFORM_REPLAY')
        zz=tf.transform(x,gene_ids)
        cvsum+=Breslow(zz,t,e).ell_grad(beta)[0]-Breslow(zz[mask],t[mask],e[mask]).ell_grad(beta)[0]
        p0=np.einsum('ij,j->i',zv,beta,optimize=False);pf=np.einsum('ij,j->i',zv,fixed,optimize=False)
        fs.append(Fold(tr,vn,tf.sha256,tf.spec,*map(c.readonly,(z,zv,t[mask],e[mask],beta,fixed,p0,pf)),
            (deepcopy(d),deepcopy(fd)),tuple(tf.report()['inactive_pathways']),c.derived_seed(row['gate_seed'],'R04_INNER_GATE',k)))
    cv=float(cvsum/e.sum());expected=float(b.cv_scores[LAMBDAS.index(b.lam)])
    c.require(abs(cv-expected)<=1e-10,'HOLD_INNER_CV_REPLAY')
    q=Prepared(block_key(task),b.sha256,registry['sha256'],row['gate_seed'],b.lam,cv,expected,tuple(fs),'')
    from dataclasses import replace
    return replace(q,binding=q.sha256)


def capture(task,record,decision,prepared):
    """Same R04 receipt schema and arithmetic; only source-specific work is repeated."""
    L.validate_record(record,task);b=decision.baseline;q=prepared
    c.require(q.binding==q.sha256,'HOLD_R07_CACHE_CHANGED')
    c.require(q.key==block_key(task) and q.baseline_sha==b.sha256 and q.lam==b.lam,'HOLD_R07_CACHE_BLOCK_BINDING')
    c.require(decision.sha256==record['fit_sha256'] and decision.gate==record['gate'] and set(record['predictions'])==set(L.METHODS),'HOLD_INNER_PARENT_FIT')
    g=decision.gate;arm='EQUAL_ENSEMBLE' if task['arm']=='ENSEMBLE' else 'SINGLE'
    c.require(g.get('bound_sources')==list(task['sources']) and g.get('arm')==arm and g.get('seed')==q.gate_seed and
        g.get('null_control') is (task['arm']=='NULL') and g.get('null_id')==task['null_id'] and
        (task['arm']!='NULL' or L.valid_hash(g.get('null_receipt_sha256'))),'HOLD_INNER_ARM_BINDING')
    sh=tuple(s.sha256 for s in decision.sources)
    c.require(sh==decision.source_hashes,'HOLD_INNER_SOURCE_CHANGED')
    c.require(sh and len(sh)==len(set(sh)),'HOLD_INNER_SOURCE_ROSTER')
    rs=[]
    for f in q.folds:
        s=np.mean([a.contribution(f.z,f.spec) for a in decision.sources],axis=0)
        v=np.mean([a.contribution(f.zv,f.spec) for a in decision.sources],axis=0)
        gg=confidence_gate(f.t,f.e,s,f.seed)
        p={L.M0:f.p0,L.MF:f.pf,L.POS:v,L.NEG:-v}
        p[L.SIGN]=p[L.POS if gg['forced']=='POS' else L.NEG];p[L.GATE]=p[L.M0 if gg['action']=='M0' else L.POS if gg['action']=='POS' else L.NEG]
        I._routed(I._pred(p,len(f.va)),gg)
        c.require(tuple(a.sha256 for a in decision.sources)==sh,'HOLD_INNER_SOURCE_CHANGED')
        rs.append(dict(train_ids=list(f.tr),validation_ids=list(f.va),transform_sha256=f.tf_hash,
            fit_sha256=c.json_hash({'transform':f.tf_hash,'beta':c.array_hash(f.beta),'fixed':c.array_hash(f.fixed),
                'outcome':c.json_hash({'t':c.array_hash(f.t),'e':c.array_hash(f.e)}),'gate':gg,'sources':sh}),
            source_hashes=list(sh),gate=gg,lambda_selected=q.lam,diagnostics=list(deepcopy(f.diag)),
            inactive_pathways=list(f.inactive),predictions={k:a.tolist() for k,a in p.items()}))
    d=dict(task_id=task['task_id'],parent_record_sha256=c.json_hash(record),status='CAPTURED',reason=None,
        registry_sha256=q.registry_sha,lambda_selected=q.lam,cv_selected_replay=q.cv,cv_selected_original=q.expected,
        selection_scope='INNER_VALIDATION_SELECTION_ASSOCIATED_NOT_INDEPENDENT',folds=rs)
    return I.validate_inner(task,record,d)
