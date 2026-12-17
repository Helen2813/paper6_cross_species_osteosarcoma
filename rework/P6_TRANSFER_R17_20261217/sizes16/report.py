"""No native compilation needed for reporting from the archives."""
import numpy as np,math,json,csv,hashlib,sys
from pathlib import Path
D=Path(__file__).resolve().parent
def check(ok):
    if not ok:raise ValueError('Input mismatch')
def verify(folder,sizes):
    obj=json.loads((folder/'lock.json').read_bytes())
    check(obj['spec']==json.loads((folder/'plan.json').read_bytes()))
    for name,digest in obj['spec'].items():
        if name!='kernel.so':check(hashlib.sha256((D/name).read_bytes()).hexdigest()==digest)
    check(set(obj['files'])=={f'n{n}_i{i}.npz' for n in sizes for i in range(0,4000,100)})
    for name,digest in obj['files'].items():check(hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest)
def load(folder,n,start):
    files=[np.load(folder/f'n{n}_i{i}.npz',allow_pickle=False) for i in range(start,start+2000,100)]
    v,s,q=[np.concatenate([f[k] for f in files]) for k in ['delta','sign','qc']]
    for f in files:f.close()
    check(q.shape==(2000,50,2) and q.min()>=0)
    ok=((q[:,:,0]>=10)&(q[:,:,1]>=2)).all(axis=1)
    check(np.array_equal(ok,np.isfinite(v).all(axis=1)) and np.isnan(v[~ok]).all())
    return v,s,q,ok
def boot(cal,observed,seed):
    # Resample both independent empirical distributions. Conditional on calibration
    # count, rank of kth bootstrap order statistic comes from Beta(k,m+1-k).
    rng=np.random.default_rng(seed)
    m=len(cal)
    count=rng.binomial(2000,m/2000,10000)
    k=np.ceil(.95*(count+1)).astype(int)
    pos=np.minimum((rng.beta(k,count+1-k)*m).astype(int),m-1)
    cuts=cal[pos]
    known=np.sort(observed[np.isfinite(observed)])
    hits=len(known)-np.searchsorted(known,cuts,side='right')
    return np.quantile(rng.binomial(2000,hits/2000)/2000,[.025,.975]).tolist()
def rows(folder,n):
    y,_,_,cy=load(folder,n,2000)
    x,sign,q,cx=load(folder,n,0)
    ds=[-.02,0.,.01,.02,.04,.08] if n<=800 else [0.,.01,.02]
    check(x.shape==(2000,len(ds)*4) and y.shape==(2000,4))
    for j,(base,rho) in enumerate([(b,r) for b in (.5,.6) for r in (.5,.95)]):
        cal=np.sort(abs(y[cy,j]))
        cut=cal[math.ceil(.95*(len(cal)+1))-1]
        for k,d in enumerate(ds):
            i=j*len(ds)+k
            v=x[:,i]
            lo,hi=boot(cal,v,[160515,n,i])
            rec=dict(n=n,events=round(n*32/58),extension=int(n>800),base=base,residual_rho=rho,delta=d,
                     planned=len(v),complete=int(cx.sum()),calibration_complete=int(cy.sum()),
                     low_pairs_folds=int((q[:,:,0]<10).sum()),low_events_folds=int((q[:,:,1]<2).sum()),
                     cutoff=float(cut),mean=float(np.nanmean(v)),sd=float(np.nanstd(v,ddof=1)),
                     above_mc95_low=lo,above_mc95_high=hi)
            for name,mask in [('positive',sign[:,i]==1),('negative',sign[:,i]==-1),
                              ('mixed',(sign[:,i]==0)&cx),('above',v>cut),('below',v< -cut),('either',abs(v)>cut)]:
                count=int(mask.sum())
                rec[name+'_n']=count
                rec[name+'_all']=count/len(v)
                rec[name+'_complete']=count/int(cx.sum())
            yield rec
def report(root):
    out=[]
    for group,sizes in [('bank',[58,100,200,400,800]),('extra',[1600,3200])]:
        folder=root/group
        verify(folder,sizes)
        for n in sizes:out.extend(rows(folder,n))
    return out
def save(out,path):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
if __name__=='__main__':
    save(report(Path(sys.argv[1])),Path(sys.argv[2]))
