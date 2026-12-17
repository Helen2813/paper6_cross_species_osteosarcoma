"""Synthetic prediction stage only. No held-out metric code."""
import json,sys,platform,hashlib,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,scipy
import synthetic as s, registry, transfer as m
from p6_clinical_core import require,array_hash,json_hash
D=Path(__file__).resolve().parent
PRIMARY=['WEIGHTED','PAIRED_VARIABLE_ALL']
PROFILES={'primary':(15034,50),'control':(2200,1),'tiny':(96,1)}
def sha(raw):return hashlib.sha256(raw).hexdigest()
def write(p,v):
    raw=json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':')).encode()
    with p.open('xb') as f:f.write(raw)
    return sha(raw)
def binding(profile):
    files=[D/(x+'.py') for x in ['capture','cached07','p6_clinical_core','p6_clinical_models','p6_reliability_paired_candidate','registry','synthetic','transfer']]+[D/'design.json']
    return dict(profile=profile,synthetic_only=True,clinical_authorization=False,
        files={p.name:sha(p.read_bytes()) for p in files},python=sys.version,numpy=np.__version__,
        scipy=scipy.__version__,platform=platform.platform(),threads={k:os.getenv(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')})
def inputs(profile):
    p,k=PROFILES[profile]
    a,b,t,e,n,g,_=s.fixture(p)
    rows=[dict(donor=x,event=int(y),clean=True) for x,y in zip(n,e)]
    plans=[v for v in registry.au_plan(rows,'PDAC_58') if v['budget']==20][:k]
    require(len(plans)==k and not any(z['reasons'] for z in plans),'ALLOCATION')
    return (a,b,t,e,n,g),plans
def task(profile,z):
    return "R14_SYN_%s_R%02d_F%d_B20"%(profile,z['rep'],z['fold'])
def signature(fit):
    if fit is None:return None
    return json_hash(dict(beta=array_hash(fit['beta']),tf=fit['tf'].sha256,lam=fit['lambda'],
        scores=fit['scores'],inner=fit['inner_receipts'],rel=fit['final_reliability_hash']))
def block(profile,data,z):
    pack=(*data,z)
    args=s.inputs(pack)
    args[-1]=task(profile,z)
    batch=m.prepare(*args)
    rel=batch[6][-1][2]
    feature=json_hash(dict(genes=batch[1],active=None if rel is None else array_hash(rel.active)))
    opts={} if profile=='control' else dict(arms=PRIMARY,nulls=[])
    rows=[]
    for model in m.train(batch,**opts):
        scores=m.predict(model,*s.test_data(pack,model['direction']))
        row={k:model[k] for k in ['arm','direction','null','source_error','target_error','transform_error','permutation']}
        for role in ['source','target']:row[role]=signature(model[role])
        row['predictions']={k:v.tolist() for k,v in scores.items()}
        rows.append(row)
    return dict(key=args[-1],plan=z,feature=feature,train_y=[array_hash(a) for a in batch[4:6]],
        test_order=z['test'],rows=rows)
def worker(args):
    profile,i,folder=args
    data,plans=inputs(profile)
    z=plans[i]
    name=task(profile,z)+'.json'
    digest=write(folder/name,block(profile,data,z))
    return name,digest
def capture(profile,folder,workers):
    folder.mkdir(parents=True,exist_ok=False)
    spec=binding(profile)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records=dict(pool.map(worker,[(profile,i,folder) for i in range(PROFILES[profile][1])]))
    return write(folder/'LOCK.json',dict(spec=spec,records=records))
if __name__=='__main__':
    print(capture(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3])))
