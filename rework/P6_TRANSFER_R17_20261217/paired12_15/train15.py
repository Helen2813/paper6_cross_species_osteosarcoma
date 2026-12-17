import capture as c,worlds as w,sys,os,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from p6_clinical_core import require,array_hash
SCENARIOS=('aligned','null','weak','reversed')
def schedule(profile,count):
    require(profile in ('pilot','full') and count>0,'PROFILE')
    return [(s,j,i) for j in range(count) for s in SCENARIOS for i in range(50 if profile=='full' or s=='aligned' else 1)]
def label(s,j):return 'R15_%s_%04d'%(s,j)
def name(s,j,i):return '%s_f%02d.json'%(label(s,j),i)
def exposure(model,l,strength):
    # Conditional population correlation of deployed score with minus log failure time.
    if model['source'] is None or model['tf'] is None:return None
    tf=model['tf']
    v=model['source']['beta']*np.sqrt(tf.arm.weights)/tf.sd
    ix=np.array(tf.arm.indices)<128
    common=l*v[ix].sum()
    var=common**2+(1-l*l)*np.sum(v[ix]**2)+np.sum(v[~ix]**2)
    return float(strength*common/np.sqrt(var)) if var else 0.
def fit(s,j,i):
    data,plans,strength,loads=w.generate(s,j)
    z=plans[i]
    key=c.task(label(s,j),z)
    args=c.s.inputs((*data,z))
    args[-1]=key
    batch=c.m.prepare(*args)
    rel=batch[6][-1][2]
    feature=c.json_hash(dict(genes=batch[1],active=None if rel is None else array_hash(rel.active)))
    rows=[]
    for model in c.m.train(batch,arms=c.PRIMARY,nulls=[]):
        d=model['direction']
        scores=c.m.predict(model,*c.s.test_data((*data,z),d))
        row={k:model[k] for k in ['arm','direction','null','source_error','target_error','transform_error','permutation']}
        for role in ['source','target']:row[role]=c.signature(model[role])
        row['predictions']={k:v.tolist() for k,v in scores.items()}
        row['population_r']=exposure(model,loads[c.m.r.DIRECTIONS.index(d)],strength)
        rows.append(row)
    return dict(key=key,plan=z,feature=feature,train_y=[array_hash(a) for a in batch[4:6]],test_order=z['test'],rows=rows)
def check(path):
    obj=json.loads(path.read_bytes())
    require(c.json_hash(obj['block'])==obj['hash'] and obj['file']==path.name,'CHECKPOINT')
    return c.sha(path.read_bytes())
def worker(arg):
    folder,k=arg
    path=folder/name(*k)
    if not path.exists():
        b=fit(*k)
        tmp=folder/(path.name+'.'+str(os.getpid())+'.part')
        c.write(tmp,dict(block=b,hash=c.json_hash(b),file=path.name))
        os.link(tmp,path)
        tmp.unlink()
    return path.name,check(path)
def run(folder,profile,count,workers):
    jobs=schedule(profile,count)
    folder.mkdir(exist_ok=True,parents=True)
    spec=c.binding(profile)
    for x in ('worlds.py','train15.py'):spec['files'][x]=c.sha((c.D/x).read_bytes())
    spec['count']=count
    cfg=folder/'PLAN.json'
    if not cfg.exists():c.write(cfg,spec)
    require(json.loads(cfg.read_bytes())==spec,'PROFILE_CHANGE')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out=dict(pool.map(worker,[(folder,k) for k in jobs]))
    return c.write(folder/'LOCK.json',dict(plan=c.sha(cfg.read_bytes()),files=out))
if __name__=='__main__':
    print(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4])))
