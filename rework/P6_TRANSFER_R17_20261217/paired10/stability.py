"""R09: post-R08 synthetic split diagnostics, no clinical rows or outer metrics."""
from split08 import *
from p6_clinical_models import strict_train_c
import json
PARENT='92c56d7608f878fcd62af93af9f04e4e6252e33e6a3df92ccac871d9b38a8238'
PROTOCOL=dict(parent=PARENT,clinical_authorization=False,synthetic_only=True,primary='WEIGHTED',control='STRUCTURAL_ALL',
    splits=10,original=0,extra='swap one event and one censor from each half of original',
    permutation_streams=2,permutations=999,primary_comparison='all 45 split pairs, same permutation seed, average over streams',
    endpoint='agreement on authorization conditional on union; include opposite signs separately',
    invalid='missing, exclude only from paired comparisons and report coverage',unit='independent world within scenario',
    repeats='retain duplicate draws',seeds='R08 stream plus R09 alternate, shared across splits')
def parent():
    p=D/'bank'
    require(R.sha(p/'LOCK.json')==PARENT,'HOLD_PARENT')
    lock=R.read(p/'LOCK.json');des=R.read(p/'design.json')
    require(lock['binding']==R.json_hash(des) and set(lock['files'])=={name(*j) for j in jobs()},'HOLD_ROSTER')
    current=manifest()
    require(all(current[k]==des[k] for k in ('engine','files','design')),'HOLD_SOURCE')
    return lock
def original(sc,w,lock):
    k=name(sc,w);p=D/'bank'/(k+'.json')
    require(R.sha(p)==lock['files'][k],'HOLD_INPUT')
    x=R.receipt(p,lock['binding'],k);d=data_for(sc,w)
    require(x['data']==base.validate(d) and len(x['blocks'])==10,'HOLD_WORLD')
    return d,x['blocks']
def partitions(local,e):
    tr=local['train'];q=base.split_task(local,e,'ONE_HALF')
    va=q['gate_validation'];out=[va]
    for j in range(1,10):
        out.append(R.stratified(tr,e,2,R.seed('R09_split',q['key'],j))[0])
    v=set(va);d=set(tr)-v;r=R.rng('R09_swap',q['key'])
    for status in (0,1):
        drop=int(r.choice([i for i in sorted(v) if e[i]==status]))
        add=int(r.choice([i for i in sorted(d) if e[i]==status]))
        v.remove(drop);v.add(add)
    out.append(sorted(v))
    for v in out:
        require(set(v)<=set(tr) and len(v)==len(set(v))==len(va) and e[v].sum()==e[va].sum(),'HOLD_PARTITION')
    return out
def block(z,data,old):
    local,args,_=base.slices(data,z)
    a,b,t,e,n,g=args
    tr=local['train'];key=z['key']+'_ONE_HALF'
    ref={(x['arm'],x['direction']):x for x in old if x['split']=='ONE_HALF'}
    out=[]
    for j,va in enumerate(partitions(local,e)):
        dev=sorted(set(tr)-set(va));dn=tuple(n[i] for i in dev)
        rel=R.fit_reliability(a[dev],b[dev],dn,dn,g,dn,controls(key))
        pairs=strict_train_c(t[va],e[va],np.arange(len(va)))[1]
        rows=[]
        for arm in ARMS:
            for di,src,tgt in zip(R.DIRECTIONS,(a,b),(b,a)):
                rec=dict(arm=arm,direction=di,actions=[None,None],error=None)
                try:
                    beta,tf,receipt=A.fit_dev(R,src[dev],tgt[dev],dn,g,rel.arm_table[arm],t[dev],e[dev])
                    vs=R._score(tf.apply(tgt[va],g),beta)
                    gates=[A.gate_decision(R,t[va],e[va],vs,R.seed(tag,key,di,arm,None)) for tag in ('independent_gate_validation_v1','R09_gate_alt')]
                    rec.update(actions=[x['action'] if x['status']=='EVALUABLE_VALIDATION_GATE' else None for x in gates],
                               p=[x['p'] for x in gates],beta=receipt['beta'],validation=R.array_hash(vs))
                except R.Hold as ex:rec['error']=str(ex)
                if j==0:
                    prev=ref[arm,di]
                    require(va==prev['va'] and dev==prev['dev'] and rec['error']==prev['error'],'HOLD_REPLAY_ROSTER')
                    if not rec['error']:
                        require(rec['beta']==prev['beta'] and rec['validation']==prev['validation_hash'] and
                                gates[0]==prev['decision'],'HOLD_R08_REPLAY')
                rows.append(rec)
        out.append(dict(index=j,validation=va,pairs=pairs,dev_events=int(e[dev].sum()),rows=rows))
    return dict(fold=z['fold'],budget=z['budget'],draws=out)
def work(args):
    root,bind,sc,w,lock=args;d,old=original(sc,w,lock)
    rows=[]
    for prev,(f,b) in zip(old,itertools.product(range(5),(10,20))):
        z=task(d,sc,w,f,b)
        require(z==prev['task'],'HOLD_PLAN')
        rows.append(block(z,d,prev['rows']))
    k=name(sc,w)
    R.write_receipt(root/(k+'.json'),bind,k,rows)
    return k
def capture09(root,workers):
    root.mkdir(exist_ok=True,parents=True)
    with (root/'.mutex').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock=parent()
        design=dict(protocol=PROTOCOL,env=R.environment(),code=R.sha(__file__))
        R.confirm_or_write(root/'design.json',design);bind=R.json_hash(design)
        todo=[(root,bind,sc,w,lock) for sc,w in jobs() if not (root/(name(sc,w)+'.json')).exists()]
        final=root/'LOCK.json'
        require(not (final.exists() and todo),'HOLD_MISSING_WORLD')
        if todo:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                for i,k in enumerate(ex.map(work,todo),1):
                    if i%10==0:print(i,k,flush=True)
        files={}
        for sc,w in jobs():
            k=name(sc,w);p=root/(k+'.json')
            v=R.receipt(p,bind,k)
            require(len(v)==10 and all(len(x['draws'])==11 and all(len(s['rows'])==4 for s in x['draws']) for x in v),'HOLD_COUNTS')
            files[k]=R.sha(p)
        R.confirm_or_write(final,dict(binding=bind,files=files))
        print(len(todo),'new worlds',R.sha(final))
if __name__=='__main__':capture09(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 3)
