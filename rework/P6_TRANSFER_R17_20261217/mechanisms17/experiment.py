"""R17 synthetic mechanics. No clinical loader."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys,os,json,hashlib
import numpy as np
import transfer as m,worlds as w
from p6_clinical_core import array_hash,require,json_hash
# strength, target loading, residual agreement on signal and noise genes
SC={'informative':(.65,.45,.70,.05),'neutral':(.65,.45,.0,.2025),
    'distractors':(.65,.45,.0,.82),'reversal':(.65,-.45,.0,.05),
    'null':(.0,.45,.70,.05)}
ARMS=['WEIGHTED','PAIRED_VARIABLE_ALL']
def generate(sc,j):
    strength,l,r,h=SC[sc]
    z,t,e=w.cohort(1701,j,strength)
    n,plans=w.plans(e)
    plan=plans[0]
    rng=np.random.default_rng([170681571,j])
    a,b=rng.normal(size=(2,58,128))
    rho=np.r_[np.full(12,r),np.full(116,h)]
    b=rho*a+np.sqrt(1-rho**2)*b
    for x,v in [(a,.45),(b,l)]:
        x[:,:12]=v*z[:,None]+np.sqrt(1-v*v)*x[:,:12]
    return a,b,n,t,e,plan
def train(data):
    a,b,n,t,e,z=data
    names=z['train']
    ix=[n.index(x) for x in names]
    g=tuple('G%03d'%k for k in range(128))
    batch=m.prepare(a[ix],b[ix],names,names,names,t[ix],e[ix],g,g,z,'R17_PRIMARY')
    rows=[]
    for model in m.train(batch,ARMS,[]):
        r=dict(direction=model['direction'],arm=model['arm'],errors=[model[k] for k in ('source_error','target_error','transform_error')])
        if not any(r['errors']):
            s=model['source']
            tf=model['tf']
            require(len(tf.arm.indices)==128 and tf.active.all(),'FEATURES')
            s1=m.r._score(s['z'],s['beta'])
            s2=m.r._score(model['target']['z'],s['beta'])
            corr=float(np.corrcoef(s1,s2)[0,1])
            require(np.isfinite(corr),'CORRELATION')
            r.update(corr=corr,warn=corr<0,transform=tf.sha256,source_lambda=s['lambda'],
                     target_lambda=model['target']['lambda'])
            for role in ('source','target'):
                r[role]=(model[role]['beta']*np.sqrt(tf.arm.weights)/tf.sd).tolist()
        rows.append(r)
    return dict(rows=rows,plan=json_hash(z),train_hash=[array_hash(x[ix]) for x in (a,b,t,e)])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(path,payload):
    tmp=path.with_suffix('.'+str(os.getpid())+'.tmp')
    with tmp.open('x') as f:json.dump(payload,f,allow_nan=False,sort_keys=True)
    os.link(tmp,path)
    tmp.unlink()
def worker(arg):
    root,j=arg
    path=root/('sim_%04d.json'%j)
    if not path.exists():
        v={sc:train(generate(sc,j)) for sc in SC}
        save(path,dict(index=j,models=v,binding=json_hash(v)))
    obj=json.loads(path.read_bytes())
    require(obj['index']==j and obj['binding']==json_hash(obj['models']),'CHECKPOINT')
    return path.name,sha(path)
def spec(n):
    d=Path(__file__).resolve().parent
    return dict(n=n,synthetic=True,python=sys.version,numpy=np.__version__,
        code={x:sha(d/x) for x in ['experiment.py','transfer.py','cached07.py','worlds.py','truth.py',
        'registry.py','p6_clinical_core.py','p6_clinical_models.py','p6_reliability_paired_candidate.py']})
def run(root,n,workers):
    root.mkdir(exist_ok=True)
    require(not (root/'LOCK.json').exists() and n>0,'LOCKED_OR_EMPTY')
    path=root/'plan.json'
    if not path.exists():save(path,spec(n))
    require(json.loads(path.read_bytes())==spec(n),'PLAN')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        files=dict(pool.map(worker,[(root,j) for j in range(n)]))
    save(root/'LOCK.json',dict(files=files,plan=sha(path)))
    return sha(root/'LOCK.json')
if __name__=='__main__':print(run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3])))
