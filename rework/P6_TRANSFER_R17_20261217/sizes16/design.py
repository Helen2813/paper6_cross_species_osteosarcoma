from pathlib import Path
from functools import lru_cache
import numpy as np
import truth,worlds,registry,ctypes as ct
SIZES=[58,100,200,400,800]
DELTAS=[-.02,0.,.01,.02,.04,.08]
BASE=[.5,.6]
RHO=[.5,.95]
TAU=truth.nominal()
def grid(cal):
    return [(b,r,d) for b in BASE for r in RHO for d in ([0.] if cal else DELTAS)]
def cohort(n,i):
    if n==58:return worlds.cohort(21,i)
    rng=np.random.default_rng([160681571,21,n,i])
    while True:
        z,a,b=rng.normal(size=(3,n))
        ft=-.65*z+np.sqrt(1-.65**2)*a
        ct=worlds.MU+b
        e=(ft<=ct).astype(int)
        if e.sum()==round(n*32/58):return z,np.exp(np.minimum(ft,ct)),e
@lru_cache(None)
def loading(goal):return truth.corr(goal,TAU)/.65
def predictors(z,i,cal):
    n=len(z)
    rng=np.random.default_rng([worlds.ROOT,22,i] if n==58 else [160681571,22,n,i])
    a,b=rng.normal(size=(2,3,n))
    u=(a[0]+a[1:])/np.sqrt(2)
    v=(b[0]+b[1:])/np.sqrt(2)
    def make(goal,x):
        l=loading(goal)
        return l*z+np.sqrt(1-l*l)*x
    return np.concatenate([make(base,u) for base in BASE]+[make(base+d,r*u+np.sqrt(1-r*r)*v) for base,r,d in grid(cal)]).T
@lru_cache(None)
def template(n,m):
    # Stratification shuffles sorted within-status ranks. Reuse their labels.
    names=['SIM%03d'%i for i in range(n)]
    events=dict(zip(names,[0]*(n-m)+[1]*m))
    out=np.empty((10,n),np.int32)
    for rep in range(10):
        for k,te in enumerate(registry.stratified(names,events,5,registry.derive('PDAC_58','outer',rep))):
            out[rep,[int(x[3:]) for x in te]]=k
    return out
def groups(e):
    return template(len(e),int(sum(e)))[:,np.argsort(np.argsort(e,kind='stable'))]
@lru_cache(None)
def engine():
    lib=ct.CDLL(str(Path(__file__).resolve().parent/'kernel.so'))
    fn=lib.uno
    fn.argtypes=[ct.c_int,ct.c_int]+[np.ctypeslib.ndpointer(dtype=d,flags='C_CONTIGUOUS') for d in [np.float64,np.int32,np.int32,np.float64,np.float64,np.int32]]
    return fn
def evaluate(t,e,groups,x):
    n,p=x.shape
    if t.shape!=(n,) or e.shape!=(n,) or groups.shape!=(10,n) or not np.isfinite(x).all():raise ValueError('INPUT')
    order=t.argsort()
    vals=np.empty((50,p))
    qc=np.empty((50,2),np.int32)
    rc=engine()(n,p,t[order],e[order].astype(np.int32),np.ascontiguousarray(groups[:,order]),np.ascontiguousarray(x[order]),vals,qc)
    if rc<0:raise ValueError('KERNEL '+str(rc))
    return vals,qc
def one(args):
    n,i=args
    cal=i>=2000
    z,t,e=cohort(n,i)
    vals,qc=evaluate(t,e,groups(e),predictors(z,i,cal))
    failed=(qc[:,0]<10)|(qc[:,1]<2)
    g=grid(cal)
    a=vals.reshape(10,5,-1,2).mean(axis=1)
    diff=a[:,2:]-a[:,[BASE.index(b) for b,r,d in g]]
    rep=diff.mean(axis=2)
    delta=rep.mean(axis=0)
    tests=np.vstack([delta,diff.mean(axis=0).T,(rep.sum(axis=0)-rep)/9])
    sign=(tests>1e-12).all(axis=0).astype(int)-(tests< -1e-12).all(axis=0).astype(int)
    if failed.any():delta[:]=np.nan;sign[:]=0
    return delta,sign,qc
