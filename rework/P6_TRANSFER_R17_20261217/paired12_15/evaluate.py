"""Post-lock synthetic evaluation. Independent digest must come from capture stdout."""
import json,sys,math,statistics,itertools
from pathlib import Path
import numpy as np
import capture as c,protocol as p
import P6_06B_SIM_EVAL_CONTRACT_r01 as h
from p6_clinical_core import require,json_hash,array_hash

def get(path,digest):
    raw=path.read_bytes()
    require(c.sha(raw)==digest,'DIGEST_MISMATCH')
    return json.loads(raw)

def verify(folder,digest):
    lock=get(folder/'LOCK.json',digest)
    profile=lock['spec']['profile']
    spec=c.binding(profile)
    for k in ('files','clinical_authorization','synthetic_only'):
        require(spec[k]==lock['spec'][k],'CODE_OR_SCOPE')
    data,plans=c.inputs(profile)
    expected={c.task(profile,z)+'.json' for z in plans}
    require(set(lock['records'])==expected=={q.name for q in folder.glob('*.json') if q.name!='LOCK.json'},'BANK')
    blocks=[]
    for z in plans:
        key=c.task(profile,z)
        name=key+'.json'
        b=get(folder/name,lock['records'][name])
        require(b['key']==key and b['plan']==z and b['test_order']==z['test'],'PLAN')
        train=[data[4].index(n) for n in z['train']]
        require(b['train_y']==[array_hash(x[train]) for x in data[2:4]],'TRAIN_BINDING')
        want={(a,d,None) for a in (p.SPEC['arms'] if profile=='control' else c.PRIMARY) for d in p.DIRS}
        if profile=='control':want.update(('WEIGHTED',d,j) for d in p.DIRS for j in range(20))
        seen=set()
        for row in b['rows']:
            idx=row['arm'],row['direction'],row['null']
            require(idx in want and idx not in seen,'DUPLICATE_OR_EXTRA')
            seen.add(idx)
            pred=row['predictions']
            require(set(pred)<={'RAW_SOURCE','TARGET_TRAINED'},'METHOD')
            for label,role in [('RAW_SOURCE','source'),('TARGET_TRAINED','target')]:
                if label in pred:
                    v=np.asarray(pred[label],float)
                    require(v.shape==(len(z['test']),) and np.isfinite(v).all() and row[role]
                            and not row[role+'_error'] and not row['transform_error'],'BAD_SCORE')
                else:require(row[role+'_error'] or row['transform_error'],'MISSING_REASON')
        require(seen==want,'INCOMPLETE')
        blocks.append(b)
    return profile,data,blocks

def scalar(rt,re,t,e,x,tau):
    # Direct product-limit calculation. Independent of the vectorized support.
    weights=[]
    credits=[]
    for i,u in enumerate(t):
        if not e[i] or u>=tau:continue
        g=1.
        for v in sorted(set(rt[(re==0)&(rt<=u)])):
            g*=1-sum((rt==v)&(re==0))/(sum(rt>=v)-sum((rt==v)&(re==1)))
        for j,w in enumerate(t):
            if w>u or (w==u and not e[j]):
                weights.append(1/(g*g))
                credits.append(weights[-1]*(.5 if abs(x[i]-x[j])<=1e-8 else float(x[i]>x[j])))
    return math.fsum(credits)/math.fsum(weights)

def status(s):
    if s.status!='PASS':return s.status
    if len(s.weights)<10:return 'LOW_PAIRS'
    if len(set(s.i))<2:return 'LOW_EARLY_EVENTS'
    return 'PASS'

def score(data,b,official=False):
    t,e,n=data[2:5]
    z=b['plan']
    te=[n.index(x) for x in z['test']]
    po=sorted(set(range(len(n)))-set(te))
    rt,re,tt,ee=t[po],e[po],t[te],e[te]
    s=h.evaluation_support(rt,re,tt,ee)
    why=status(s)
    info=dict(status=why,tau=s.tau,g_tau=s.g_tau,pairs=0 if s.i is None else len(s.i),
              events=0 if s.i is None else len(set(s.i)),inputs=[array_hash(x) for x in [rt,re,tt,ee]],
              edges=None if s.i is None else [array_hash(x) for x in [s.i,s.j,s.weights]])
    if official:
        import sksurv
        from sksurv.metrics import concordance_index_ipcw
        from sksurv.util import Surv
        require(sksurv.__version__=='0.23.1','REFERENCE_VERSION')
        train,test=[Surv.from_arrays(y.astype(bool),x) for x,y in [(rt,re),(tt,ee)]]
    values=[]
    for r in b['rows']:
        for label,role in [('RAW_SOURCE','source'),('TARGET_TRAINED','target')]:
            x=r['predictions'].get(label)
            reason=r[role+'_error'] or r['transform_error'] or (why if why!='PASS' else None)
            val=err=referr=None
            if reason is None:
                val=h.uno_on_support(s,x)
                err=abs(val-scalar(rt,re,tt,ee,x,s.tau))
                require(err<=1e-12,'PAIR_MISMATCH')
                if official:
                    referr=abs(val-float(concordance_index_ipcw(train,test,np.asarray(x),tau=s.tau,tied_tol=h.TOL)[0]))
                    require(referr<=1e-12,'REFERENCE_MISMATCH')
            values.append(dict(arm=r['arm'],direction=r['direction'],null=r['null'],method=label,
                               uno=val,reason=reason,scalar_error=err,reference_error=referr))
    return dict(key=b['key'],support=info,metrics=values),s

def adapt(b,out):
    z=b['plan']
    for d in p.DIRS:
        rows={v['arm']:v for v in out['metrics'] if v['direction']==d and v['method']=='RAW_SOURCE' and v['null'] is None}
        require(set(rows)==set(c.PRIMARY),'PRIMARY_ROWS')
        yield dict(**p.SPEC['primary_slice'],rep=z['rep'],fold=z['fold'],direction=d,allocated=True,
            fold_binding=json_hash(z),support_binding=json_hash(out['support']),feature_binding=b['feature'],
            uno={a:rows[a]['uno'] if a in rows else None for a in p.SPEC['arms']},
            reasons={a:rows[a]['reason'] if a in rows else 'OUTSIDE_PRIMARY_RUN' for a in p.SPEC['arms']})

def influence(names,blocks,supports):
    # Keep reference weights and all training fits fixed.
    drops={n:[] for n in names}
    for b,s in zip(blocks,supports):
        ids=b['test_order']
        for n in names:
            keep=None
            if status(s)=='PASS':
                keep=np.ones(len(s.i),bool)
                if n in ids:
                    k=ids.index(n)
                    keep=(s.i!=k)&(s.j!=k)
                if keep.sum()<10 or len(set(s.i[keep]))<2:keep=None
            for d in p.DIRS:
                vals={}
                for row in b['rows']:
                    if row['direction']!=d:continue
                    v=row['predictions'].get('RAW_SOURCE')
                    if v is None or keep is None:continue
                    x=np.asarray(v)
                    diff=x[s.i[keep]]-x[s.j[keep]]
                    vals[row['arm']]=float(np.average((diff>h.TOL)+.5*(abs(diff)<=h.TOL),weights=s.weights[keep]))
                drops[n].append(vals[c.PRIMARY[0]]-vals[c.PRIMARY[1]] if len(vals)==2 else None)
    return {k:dict(paired=sum(x is not None for x in v),delta=statistics.mean(v) if len(v)==100 and None not in v else None) for k,v in drops.items()}

def evaluate(folder,digest,official=False):
    profile,data,blocks=verify(folder,digest)
    raw=[score(data,b,official) for b in blocks]
    outputs,supports=zip(*raw)
    vs=[x for y in outputs for x in y['metrics'] if x['uno'] is not None]
    result=dict(profile=profile,lock=digest,synthetic_only=True,reference_requested=official,
        reference_checks=sum(v['reference_error'] is not None for v in vs),
        checked=len(vs),max_scalar_error=max((x['scalar_error'] for x in vs),default=None),outputs=outputs,
        code={f.name:c.sha(f.read_bytes()) for f in map(Path,[__file__,p.__file__,h.__file__])})
    if profile=='primary':
        rows=[row for b,y in zip(blocks,outputs) for row in adapt(b,y)]
        result['primary']=p.aggregate(rows)[p.SPEC['primary_comparison']]
        result['deletions']=influence(data[4],blocks,supports)
    return result
if __name__=='__main__':
    require(len(sys.argv)==4 or (len(sys.argv)==5 and sys.argv[4]=='--reference'),'ARGS')
    out=evaluate(Path(sys.argv[1]),sys.argv[2],len(sys.argv)==5)
    print(c.write(Path(sys.argv[3]),out))
