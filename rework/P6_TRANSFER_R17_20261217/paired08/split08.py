"""Synthetic paired split study, prediction-only. No clinical inputs."""
import runner as base
from runner import R,A,np,Path,require,fcntl
import itertools,concurrent.futures,sys
D=Path(__file__).resolve().parent
GROUP='PDAC_58'
ARMS=('WEIGHTED','STRUCTURAL_ALL')
DESIGN=dict(scenarios=list(R.SCENARIOS),worlds=list(range(8100,8120)),p=48,budgets=[10,20],folds=list(range(5)),
            population=GROUP,arms=list(ARMS),gate_splits=list(base.SPLITS),directions=list(R.DIRECTIONS),
            dev_lambda=1,gate_permutations=999,outer_repeat=0,baseline='same arm tuned on entire budget',
            primary='WEIGHTED',secondary='STRUCTURAL_ALL',clinical_authorization=False)
def data_for(sc,w):
    a,b,t,e,n,groups=R.world(sc,48,w)
    g=tuple('G%05d'%i for i in range(48))
    return a,b,t,e,n,n,g,g,groups
def task(data,sc,w,fold,budget):
    key=f'R08_{sc}_{w}_F{fold}_B{budget}'
    z=R.allocation(data[-1],data[3],f'R08_{sc}_{w}',0,fold,GROUP,budget)
    require(not z['reasons'],'HOLD_ALLOCATION:'+key)
    return dict(**z,pop=GROUP,rep=0,fold=fold,budget=budget,key=key,k=8,p=48)
def controls(k):
    # Only deterministic arms enter R08. Unused random control draws do not affect them.
    return R.Config(k=8,controls=1,root=R.seed('controls',k))
def fit(z,data):
    local,args,_=base.slices(data,z)
    a,b,t,e,n,g=args;tr,te=local['train'],local['test']
    key=z['key']
    parts=R.cache_partitions(a[tr],b[tr],g,n[:len(tr)],local['inner'],controls(key))
    baseline={}
    for arm in ARMS:
        for direction,target in zip(R.DIRECTIONS,(b,a)):
            try:
                m=R.fit_modality(R.transforms(target[tr],g,parts,arm),t,e)
                pred=R._score(m['tf'].apply(target[te],g),m['beta'])
                baseline[arm,direction]=dict(pred=pred.tolist(),lam=m['lambda'],beta=R.array_hash(m['beta']),error=None)
            except R.Hold as ex:baseline[arm,direction]=dict(pred=None,error=str(ex))
    rows=[]
    for split in base.SPLITS:
        q=base.split_task(local,e,split)
        va=q['gate_validation'];dev=sorted(set(tr)-set(va))
        require(set(dev).isdisjoint(va) and set(dev+va)==set(tr) and not set(tr)&set(te),'HOLD_SPLIT')
        ids=tuple(n[i] for i in dev)
        rel=R.fit_reliability(a[dev],b[dev],ids,ids,g,ids,controls(q['key']))
        for arm in ARMS:
            for direction,src,tgt in zip(R.DIRECTIONS,(a,b),(b,a)):
                rec=dict(direction=direction,arm=arm,split=split,dev=dev,va=va,dev_events=int(e[dev].sum()),baseline=baseline[arm,direction],raw=None,decision=None,error=None)
                try:
                    beta,tf,receipt=A.fit_dev(R,src[dev],tgt[dev],ids,g,rel.arm_table[arm],t[dev],e[dev])
                    vs=R._score(tf.apply(tgt[va],g),beta)
                    dec=A.gate_decision(R,t[va],e[va],vs,R.seed('independent_gate_validation_v1',q['key'],direction,arm,None))
                    raw=R._score(tf.apply(tgt[te],g),beta)
                    require(np.isfinite(raw).all(),'HOLD_RAW')
                    rec.update(raw=raw.tolist(),decision=dec,beta=receipt['beta'],validation_hash=R.array_hash(vs))
                except R.Hold as ex:rec.update(error=str(ex))
                rows.append(rec)
    return dict(task=z,rows=rows)
def jobs():
    return [(sc,w) for sc in R.SCENARIOS for w in DESIGN['worlds']]
def name(sc,w):return f'{sc}_{w}'
def worker(args):
    root,binding,sc,w=args
    data=data_for(sc,w);k=name(sc,w)
    blocks=[fit(task(data,sc,w,f,b),data) for f,b in itertools.product(DESIGN['folds'],DESIGN['budgets'])]
    R.write_receipt(root/(k+'.json'),binding,k,dict(data=base.validate(data),blocks=blocks))
    return k
def manifest():
    A.parent_import(D)
    return dict(design=DESIGN,env=R.environment(),engine=R.code_binding(),files={k:R.sha(D/k) for k in ('split08.py','runner.py','adapter.py',Path(A.__file__).name)})
def capture(root,workers):
    root.mkdir(exist_ok=True,parents=True)
    with (root/'.mutex').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m=manifest();R.confirm_or_write(root/'design.json',m)
        binding=R.json_hash(m);todo=[];lock=root/'LOCK.json'
        for sc,w in jobs():
            k=name(sc,w);p=root/(k+'.json')
            if p.exists():R.receipt(p,binding,k)
            else:
                require(not lock.exists(),'HOLD_LOST_CAPTURE')
                todo.append((root,binding,sc,w))
        if todo:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                for i,k in enumerate(ex.map(worker,todo),1):
                    if i%10==0:print(i,k,flush=True)
        files={}
        for sc,w in jobs():
            k=name(sc,w);p=root/(k+'.json')
            q=R.receipt(p,binding,k)
            require(len(q['blocks'])==10 and all(len(b['rows'])==8 for b in q['blocks']),'HOLD_CAPTURE')
            files[k]=R.sha(p)
        R.confirm_or_write(lock,dict(binding=binding,files=files))
        print('new',len(todo),'lock',R.sha(lock))
if __name__=='__main__':capture(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 3)
