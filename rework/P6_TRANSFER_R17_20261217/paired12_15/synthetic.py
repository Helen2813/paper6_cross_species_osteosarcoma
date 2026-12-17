import numpy as np
import registry,transfer as m
from p6_clinical_core import array_hash,require
import time,json,scipy,sys,collections

def fixture(p=2200):
    rng=np.random.default_rng(13017)
    names=tuple('SIM%03d'%i for i in range(58))
    g=tuple('G%05d'%i for i in range(p))
    a=rng.normal(size=(58,p))
    rho=np.linspace(-.7,.95,p)
    b=5+2*(rho*a+np.sqrt(1-rho**2)*rng.normal(size=a.shape))
    a[:,0]=1
    b[:,1]=0
    t=np.round(1+100*rng.exponential(size=58)*np.exp(-.5*a[:,-1]),1)
    e=rng.permutation([1]*32+[0]*26)
    rows=[dict(donor=n,event=int(v),clean=True) for n,v in zip(names,e)]
    plan=next(z for z in registry.au_plan(rows,'PDAC_58') if z['budget']==20)
    return a,b,t,e,names,g,plan

def inputs(data):
    a,b,t,e,n,g,z=data
    tr=z['train']
    i=[n.index(x) for x in tr]
    return [a[i],b[i],tr,tr,tr,t[i],e[i],g,g,z,'R13_SYN_P%d_PDAC58_R00_F0_B20'%len(g)]

def test_data(data,d):
    a,b,t,e,n,g,z=data
    return (b if d=='ARRAY_TO_RNA' else a)[[n.index(x) for x in z['test']]],z['test'],g

def smoke(p=2200,full=True):
    start=time.monotonic()
    data=fixture(p)
    batch=m.prepare(*inputs(data))
    rows=[]
    base={}
    opts={} if full else dict(arms=['WEIGHTED','PAIRED_VARIABLE_ALL'],nulls=[])
    for model in m.train(batch,**opts):
        d=model['direction']
        scores=m.predict(model,*test_data(data,d))
        hashes={k:array_hash(v) for k,v in scores.items()}
        if model['arm']=='WEIGHTED':
            if model['null'] is None:base[d]=hashes.get('TARGET_TRAINED')
            else:require(base[d] is not None and hashes.get('TARGET_TRAINED')==base[d],'TARGET_CHANGED')
        row={k:model[k] for k in ('direction','arm','null','source_error','target_error','transform_error','permutation','fixed')}
        row['scores']=hashes
        for role in ('source','target'):
            fit=model[role]
            if fit:row[role]=dict(penalty=fit['lambda'],beta=array_hash(fit['beta']),tf=fit['tf'].sha256)
        rows.append(row)
    require(len(set((x['direction'],x['arm'],x['null']) for x in rows))==(130 if full else 4),'BAD_COUNT')
    return dict(p=p,seconds=time.monotonic()-start,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
                n_train=len(batch[2]),n_test=len(batch[3]),complete=sum(len(x['scores'])==2 for x in rows),
                partitions=[m.audit(x[2]) for x in batch[6]],rows=rows)
if __name__=='__main__':
    print(json.dumps([smoke(),smoke(15034,False)],indent=2,allow_nan=False))
