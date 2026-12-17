"""Fixed score resolution. Each world is an independent simulation unit."""
import sys,json,numpy as np,worlds as w,truth,registry
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import P6_06B_SIM_EVAL_CONTRACT_r01 as H
from p6_clinical_core import require
from capture import write
NOM=truth.nominal()
GRID=[(base,rho,d) for base in (.5,.6) for rho in (.5,.95) for d in (-.02,0.,.01,.02,.04,.08)]
@lru_cache(None)
def rc(v):return truth.corr(v,NOM)
def scores(z,idx):
    # Two directions share half the residual variance. Each score is fixed across folds.
    rng=np.random.default_rng([w.ROOT,22,idx])
    a,b=rng.normal(size=(2,3,58))
    u=(a[0]+a[1:])/np.sqrt(2)
    v=(b[0]+b[1:])/np.sqrt(2)
    def make(r,x):return (r/.65)*z+np.sqrt(1-(r/.65)**2)*x
    return np.array([[make(rc(base+d),rho*u+np.sqrt(1-rho*rho)*v),make(rc(base),u)] for base,rho,d in GRID])
def splits(e):
    n=tuple('SIM%03d'%i for i in range(58))
    out=[]
    for rep in range(10):
        for te in registry.stratified(n,dict(zip(n,e)),5,registry.derive('PDAC_58','outer',rep)):
            out.append([int(x[3:]) for x in te])
    return out
def fast(t,e,tests):
    # Continuous, distinct observed times only. Padded test positions are masked.
    require(len(set(t))==58,'TIES_REQUIRE_CONTRACT')
    mask=np.ones((50,58),bool)
    te=np.full((50,12),-1,int)
    for k,q in enumerate(tests):
        mask[k,q]=False
        te[k,:len(q)]=q
    tau=np.nanquantile(np.where(mask & (e==1),t,np.nan),.8,axis=1)
    tau=np.minimum(tau,np.nextafter(np.max(np.where(mask,t,0.),axis=1),-np.inf))
    order=t.argsort()
    mm=mask[:,order]
    risk=mm[:,::-1].cumsum(1)[:,::-1]
    km=np.cumprod(1-mm*(1-e[order])/np.maximum(risk,1),axis=1)
    g=km[:,order.argsort()]
    require(np.all(np.min(np.where(t<=tau[:,None],g,1),axis=1)>0),'CENSOR_SUPPORT')
    x=t[te]
    valid=(te>=0)&(x<tau[:,None])&(e[te]==1)
    f,i,j=np.nonzero(valid[:,:,None] & (x[:,:,None]<x[:,None,:]) & (te[:,None,:]>=0))
    a,b=te[f,i],te[f,j]
    counts=np.bincount(f,minlength=50)
    early=np.bincount(np.unique(f*58+a)//58,minlength=50)
    wt=g[f,a]**-2
    return tau,f,a,b,wt,(counts>=10)&(early>=2)
def one(index):
    z,t,e=w.cohort(21,index)
    pred=scores(z,index)
    tests=splits(e)
    tau,f,a,b,wt,ok=fast(t,e,tests)
    if not ok.all():return dict(id=index,failed=int(sum(~ok)))
    # Aggregate normalized pair weights across the five folds per repetition.
    weights=np.zeros((10,58,58))
    np.add.at(weights,(f//5,a,b),wt/np.bincount(f,wt)[f]/5)
    i,j=np.nonzero(weights.sum(0))
    diff=pred[...,i]-pred[...,j]
    credit=(diff>H.TOL)+.5*(np.abs(diff)<=H.TOL)
    per=(credit[:,0]-credit[:,1])@weights[:,i,j].T
    means=per.mean((1,2))
    m=per.mean(1)
    test=np.column_stack([means,per.mean(2),(m.sum(1)[:,None]-m)/9])
    sign=np.all(test>1e-12,axis=1).astype(int)-np.all(test< -1e-12,axis=1).astype(int)
    return dict(id=index,failed=0,sign=sign.tolist(),delta=means.tolist(),tau=float(tau.mean()))
if __name__=='__main__':
    n=int(sys.argv[2])
    with ProcessPoolExecutor(max_workers=int(sys.argv[3])) as pool:
        results=list(pool.map(one,range(n),chunksize=10))
    print(write(Path(sys.argv[1]),dict(nominal_tau=NOM,grid=GRID,results=results)))
