"""R10, new synthetic bank only. No external data or evaluation in capture."""
from split08 import *
from stability import partitions
import json
RULES=('SINGLE','MAJ6','AGREE2','STRICT3')
SPEC=dict(synthetic_only=True,clinical_authorization=False,scenarios=list(R.SCENARIOS),
    worlds=list(range(8200,8220)),pop=GROUP,dimensions=48,folds=list(range(5)),budgets=[10,20],
    arms=list(ARMS),directions=list(R.DIRECTIONS),primary_arm='WEIGHTED',control='STRUCTURAL_ALL',
    split='R09 first ten equal halves; R08 allocation names with fresh world ids',dev_ridge=1,
    gate='999 permutations common stream across halves',original='first split as-is',
    policies={'MAJ6':'at least six votes in one direction','AGREE2':'at least two same and no opposing votes','STRICT3':'at least three same and no opposing votes'},
    prediction='mean of winning signed scores standardized on each development target; original unscaled; first winning member sensitivity',
    fallback='same full budget tuned target ridge for each arm',missing='invalid decision is unknown, all ten required for vote policies',
    loss='delta Uno C <= -0.02',gain='delta >= 0.02',reference='outer pool IPCW; require ten pairs and two distinct earlier events',
    reporting='planned, allowed, evaluated, conditional and joint loss, net delta, no transfer, matched random thinning of single on common evaluable folds within scenario, budget, arm, direction',
    inference='descriptive, world is unit; paired effect versus SINGLE and target. Do not promote a winner.')
def choose(actions,rule):
    require(rule in RULES and len(actions)==10 and all(x in ('POS','NEG','M0',None) for x in actions),'HOLD_VOTES')
    if rule=='SINGLE':return actions[0]
    if None in actions:return None
    for a,b in [('POS','NEG'),('NEG','POS')]:
        if rule=='MAJ6' and actions.count(a)>=6:return a
        if rule!='MAJ6' and actions.count(a)>=(2 if rule=='AGREE2' else 3) and b not in actions:return a
    return 'M0'
def decision(draws,rule):
    a=choose([d['action'] for d in draws],rule)
    if a in ('M0',None):return dict(action=a,members=[],pred=None,first=None)
    ix=[0] if rule=='SINGLE' else [j for j,d in enumerate(draws) if d['action']==a]
    sign=1 if a=='POS' else -1
    first=sign*np.asarray(draws[ix[0]]['raw'])
    pred=first if rule=='SINGLE' else sign*np.mean([(np.array(draws[j]['raw'])-draws[j]['mu'])/draws[j]['sd'] for j in ix],axis=0)
    require(np.isfinite(pred).all(),'HOLD_PRED')
    return dict(action=a,members=ix,pred=pred.tolist(),first=first.tolist())
def fit_block(z,data):
    local,args,_=base.slices(data,z)
    a,b,t,e,n,g=args;tr,te=local['train'],local['test']
    parts=R.cache_partitions(a[tr],b[tr],g,n[:len(tr)],local['inner'],controls(z['key']))
    table={}
    for arm in ARMS:
        for di,tgt in zip(R.DIRECTIONS,(b,a)):
            q=dict(arm=arm,direction=di,baseline=None,base_error=None,draws=[])
            try:
                m=R.fit_modality(R.transforms(tgt[tr],g,parts,arm),t,e)
                q.update(baseline=R._score(m['tf'].apply(tgt[te],g),m['beta']).tolist(),lam=m['lambda'],beta=R.array_hash(m['beta']))
            except R.Hold as ex:q['base_error']=str(ex)
            table[arm,di]=q
    key=z['key']+'_ONE_HALF';splits=partitions(local,e)[:10]
    for va in splits:
        dev=sorted(set(tr)-set(va));dn=tuple(n[i] for i in dev)
        rel=R.fit_reliability(a[dev],b[dev],dn,dn,g,dn,controls(key))
        for arm in ARMS:
            for di,src,tgt in zip(R.DIRECTIONS,(a,b),(b,a)):
                rec=dict(action=None,error=None)
                try:
                    beta,tf,receipt=A.fit_dev(R,src[dev],tgt[dev],dn,g,rel.arm_table[arm],t[dev],e[dev])
                    score=lambda idx:R._score(tf.apply(tgt[idx],g),beta)
                    d=score(dev);vs=score(va)
                    dec=A.gate_decision(R,t[va],e[va],vs,R.seed('independent_gate_validation_v1',key,di,arm,None))
                    action=dec['action'] if dec['status']=='EVALUABLE_VALIDATION_GATE' else None
                    if action in ('POS','NEG'):require(d.std()>1e-12,'HOLD_SCALE')
                    rec.update(action=action,raw=score(te).tolist(),mu=float(d.mean()),sd=float(d.std()),p=dec['p'],
                        status=dec['status'],beta=receipt['beta'],validation_hash=R.array_hash(vs))
                except R.Hold as ex:rec['error']=str(ex)
                table[arm,di]['draws'].append(rec)
    for q in table.values():q['policies']={r:decision(q['draws'],r) for r in RULES}
    return dict(task=z,splits=splits,rows=list(table.values()))
def roster():return list(itertools.product(R.SCENARIOS,SPEC['worlds']))
def design():
    m=manifest()
    return dict(protocol=SPEC,engine=m['engine'],env=m['env'],code={**m['files'],**{k:R.sha(D/k) for k in ('stability.py','vote10.py')}})
def work(args):
    root,binding,sc,w=args
    d=data_for(sc,w);k=name(sc,w)
    rows=[fit_block(task(d,sc,w,f,b),d) for f,b in itertools.product(range(5),(10,20))]
    R.write_receipt(root/(k+'.json'),binding,k,dict(data=base.validate(d),blocks=rows))
    return k
def capture10(root,workers):
    root.mkdir(exist_ok=True,parents=True)
    with (root/'.mutex').open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m=design();R.confirm_or_write(root/'design.json',m);bind=R.json_hash(m)
        todo=[(root,bind,s,w) for s,w in roster() if not (root/(name(s,w)+'.json')).exists()]
        final=root/'LOCK.json'
        require(not (final.exists() and todo),'HOLD_LOST_CAPTURE')
        if todo:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                for i,k in enumerate(ex.map(work,todo),1):
                    if i%10==0:print(i,k,flush=True)
        files={}
        for sc,w in roster():
            k=name(sc,w);p=root/(k+'.json');q=R.receipt(p,bind,k)
            require(len(q['blocks'])==10 and all(len(b['rows'])==4 for b in q['blocks']),'HOLD_COUNT')
            files[k]=R.sha(p)
        R.confirm_or_write(final,dict(binding=bind,files=files))
        print(len(todo),'new worlds',R.sha(final))
if __name__=='__main__':capture10(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 3)
