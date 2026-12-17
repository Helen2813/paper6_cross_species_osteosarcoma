"""Paired R07 candidate. Only invented data are accepted by this CLI."""
from pathlib import Path
import importlib.metadata as md, json,sys,fcntl,collections,statistics,math
import P6_RELIABILITY_MULTIWORLD_RUNNER_r03 as R
import P6_RELIABILITY_INDEPENDENT_GATE_AUDIT_r04 as A
import adapter
from p6_reliability_paired_candidate import paired_input
from p6_clinical_core import require
import numpy as np
D=Path(__file__).resolve().parent
SPLITS=('ONE_HALF','ONE_THIRD')
def fixture():
    a,b,t,e,n,groups=R.world('ALIGNED_RELIABLE_SIGNAL',48,8001)
    g=tuple('G%05d'%i for i in range(48))
    return (a.copy(),b.copy(),t.copy(),e.copy(),n,n,g,g,groups)
def validate(data):
    a,b,t,e,n,m,g,h,groups=data
    require(g==h,'HOLD_FEATURE_ORDER')
    paired_input(a,b,n,m,g,n)
    require(t.shape==e.shape==(len(n),) and np.isfinite(t).all() and (t>0).all() and np.isin(e,[0,1]).all(),'HOLD_ENDPOINT')
    require(set(groups)==set(R.POPS),'HOLD_GROUP_KEYS')
    parent=set(range(len(n)))
    for label in R.POPS:
        ix=groups[label]
        require(len(set(ix))==len(ix) and set(ix)<=parent and (len(ix),int(e[list(ix)].sum()))==R.COUNTS[label],'HOLD_GROUP')
        parent=set(ix)
    return R.json_hash(dict(ids=n,genes=g,groups=groups,arrays=[R.array_hash(x) for x in (a,b,t,e)]))
def plan(data,profile):
    e,groups=data[3],data[-1]
    tasks=[]
    for pop in R.POPS:
        for rep in range(10):
            for fold in range(5):
                for budget in R.BUDGETS:
                    z=R.allocation(groups,e,'R07_SYNTH',rep,fold,pop,budget)
                    key=f'{pop}_R{rep:02d}_F{fold}_B{budget}'
                    tasks.append(dict(**z,pop=pop,rep=rep,fold=fold,budget=budget,key=key,k=8,p=48))
    require(len(set(t['key'] for t in tasks))==1200,'HOLD_PLAN')
    if profile=='plan':return tasks
    require(profile in ('smoke','pilot'),'HOLD_PROFILE')
    return [t for t in tasks if t['pop']=='PDAC_58' and t['rep']==0 and t['fold']==0 and (profile=='pilot' or t['budget'] in (10,40))]
def slices(data,z):
    a,b,t,e,n,m,g,h,groups=data
    tr,te,po=z['train'],z['test'],z['pool']
    require(len(set(tr+te))==len(tr+te) and set(tr)<=set(po) and set(po).isdisjoint(te) and set(po+te)==set(groups[z['pop']]),'HOLD_OVERLAP')
    require(sorted(sum(z['inner'],[]))==sorted(tr) and len(z['inner'])==3,'HOLD_INNER')
    require(z['p']==len(g) and g==h and n==m,'HOLD_ALIGNMENT')
    order=tr+te
    # Only a predeclared grid crosses from the reference population. No nonbudget labels in fitting.
    times=R.grid(t[po],e[po])
    local=dict(z,train=list(range(len(tr))),test=list(range(len(tr),len(order))),pool=[],
               inner=[[tr.index(i) for i in v] for v in z['inner']])
    return local,(a[order],b[order],t[tr],e[tr],tuple(n[i] for i in order),g),times
def split_task(local,e,label):
    va=local['inner'][0] if label=='ONE_THIRD' else R.stratified(local['train'],e,2,R.seed('R07_half',local['key']))[0]
    require(len(local['train'])-len(va)>=6 and len(va)>0,'HOLD_DEV_SIZE')
    return dict(local,key=local['key']+'_'+label,gate_validation=sorted(va))
def fit(data,z):
    if z['reasons']:
        return dict(base=dict(key=z['key'],status='NOT_EVALUABLE_BUDGET',reasons=z['reasons'],rows=[]),split={})
    local,args,times=slices(data,z)
    base=adapter.capture(local,*args,times)
    R.validate_fit(local,base)
    return dict(base=base,split={l:adapter.split_capture(R,split_task(local,args[3],l),base,*args) for l in SPLITS})
def verify(data,z,block):
    base=block['base']
    R.validate_fit(z,base)
    if z['reasons']:
        require(block['split']=={},'HOLD_INELIGIBLE')
        return
    local,args,times=slices(data,z)
    require(base['train_ids']==[data[4][i] for i in z['train']] and base['test_ids']==[data[4][i] for i in z['test']] and base['times']==times,'HOLD_ROSTER')
    require(set(block['split'])==set(SPLITS),'HOLD_SPLITS')
    for label,f in block['split'].items():
        A.check_block(R,split_task(local,args[3],label),f,base)
        for r in f['rows']:
            p=r['predictions'];dec=r['decision']
            if dec and dec['action'] in ('POS','NEG'):
                sign=1 if dec['action']=='POS' else -1
                require(np.array_equal(p['INDEPENDENT_SPLIT_GATE'],sign*np.array(p['SPLIT_SOURCE_RAW'])),'HOLD_SIGN_ROUTE')
def manifest(data,profile,tasks):
    A.parent_import(D)
    return dict(scope='R07_SYNTHETIC_ONLY',clinical_authorization=False,profile=profile,identity=validate(data),
        tasks=tasks,engine=R.code_binding(),versions=R.environment(),files={f:R.sha(D/f) for f in ('runner.py','adapter.py',Path(A.__file__).name)})
def capture_all(root,profile,limit=None):
    data=fixture()
    tasks=plan(data,profile)
    m=manifest(data,profile,tasks)
    R.confirm_or_write(root/'manifest.json',m)
    if profile=='plan':return {'planned':len(tasks),'allocated':sum(not z['reasons'] for z in tasks)}
    binding=R.json_hash(m);files={};new=0
    lock=root/'PREDICTION_LOCK.json'
    for z in tasks:
        k=z['key'];p=root/'fit'/(k+'.json')
        if not p.exists():
            require(not lock.exists(),'HOLD_LOST_LOCKED_BLOCK')
            if limit is not None and new>=limit:return dict(status='PARTIAL',new=new)
            f=fit(data,z);verify(data,z,f);R.write_receipt(p,binding,k,f);new+=1
        verify(data,z,R.receipt(p,binding,k));files[k]=R.sha(p)
    require(set(p.stem for p in (root/'fit').glob('*.json'))==set(files),'HOLD_EXTRA_BLOCK')
    R.confirm_or_write(lock,dict(binding=binding,files=files))
    return dict(status='LOCKED',new=new,sha256=R.sha(lock))

def scores(data,z,f,official=False):
    if z['reasons']:return dict(reasons=z['reasons'],rows=[])
    t,e=data[2:4];po,te=z['pool'],z['test']
    pt,pe,tt,ee=t[po],e[po],t[te],e[te]
    s=R.H.evaluation_support(pt,pe,tt,ee);sr=R.E.support_report(s)
    valid=s.status=='PASS' and sr['pairs']>=10 and sr['distinct_earlier_events']>=2
    if official:
        api,S=R.E.official_api()
        train,test=S.from_arrays(pe.astype(bool),pt),S.from_arrays(ee.astype(bool),tt)
    def uno(v):
        if v is None or not valid:return None
        v=np.asarray(v,float)
        c=float(R.H.uno_on_support(s,v))
        if official:
            ref=float(api(train,test,v,tau=s.tau,tied_tol=R.H.TOL)[0])
            require(math.isfinite(ref) and abs(c-ref)<=1e-12,'HOLD_REFERENCE');return ref
        return c
    rows=[]
    baseline={r['direction']:uno(r['predictions'].get('TARGET_TRAINED')) for r in f['base']['rows'] if r['arm']=='STRUCTURAL_ALL'}
    for label,block in [('APPARENT',f['base']),*f['split'].items()]:
        for r in block['rows']:
            di=r['direction'];q={k:uno(v) for k,v in r['predictions'].items()}
            dec=r.get('gate') if label=='APPARENT' else r['decision']
            known=bool(dec) and (label=='APPARENT' or dec['status']=='EVALUABLE_VALIDATION_GATE')
            auth=(dec['action']!='M0') if known else None
            val=q.get('GATED' if label=='APPARENT' else 'INDEPENDENT_SPLIT_GATE')
            def delta(x):return None if x is None or val is None or not known else val-x
            u=delta(q.get('TARGET_TRAINED'))
            J=None if auth is None or (auth and u is None) else int(auth and u<=-.02)
            rows.append(dict(split=label,direction=di,arm=r['arm'],null_index=r['null_index'],status=r['status'],
                      gate_status='APPARENT_TRAIN' if label=='APPARENT' and known else (dec or {}).get('status','MISSING'),
                      authorized=auth,uno=q,matched_delta=u,structural_delta=delta(baseline[di]),joint_loss_002=J))
    out=dict(support=sr,supported=valid,rows=rows)
    if official:
        out['full_budget_metrics']=adapter.official(z,f['base'],t,e,data[4],data[-1])
        R.validate_eval(z,out['full_budget_metrics'])
    return out

def evaluate_all(root,profile,expected,official=False):
    data=fixture();tasks=plan(data,profile)
    m=manifest(data,profile,tasks);require(R.read(root/'manifest.json')==m,'HOLD_MANIFEST')
    lock=root/'PREDICTION_LOCK.json';require(R.sha(lock)==expected,'HOLD_EXTERNAL_LOCK')
    x=R.read(lock);binding=R.json_hash(m)
    require(x['binding']==binding and set(x['files'])=={z['key'] for z in tasks},'HOLD_LOCK')
    def get(z):
        k=z['key'];p=root/'fit'/(k+'.json')
        require(R.sha(p)==x['files'][k],'HOLD_CHANGED_CAPTURE')
        v=R.receipt(p,binding,k);verify(data,z,v);return v
    for z in tasks:get(z)
    mode='REFERENCE' if official else 'LOCAL_ONLY'
    if official:R.E.official_api()
    folder=root/mode
    eb=R.json_hash([expected,mode,md.version('scikit-survival') if official else None])
    rep=dict(mode=mode,profile=profile,clinical_authorization=False,synthetic_only=True,lock=expected,blocks={})
    files={}
    for z in tasks:
        k=z['key'];p=folder/(k+'.json')
        if not p.exists():
            require(not (folder/'EVAL_LOCK.json').exists(),'HOLD_MISSING_EVAL')
            R.write_receipt(p,eb,k,scores(data,z,get(z),official))
        q=R.receipt(p,eb,k);files[k]=R.sha(p)
        require(len(q['rows'])==(0 if z['reasons'] else 390),'HOLD_EVAL_ROWS')
        counts={}
        for label in ('APPARENT',*SPLITS):
            for di in R.DIRECTIONS:
                r=[v for v in q['rows'] if v['split']==label and v['direction']==di]
                counts[label+'_'+di]=dict(planned=len(r),unknown_gate=sum(v['authorized'] is None for v in r),
                    matched=sum(v['matched_delta'] is not None for v in r),authorized=sum(v['authorized'] is True for v in r),
                    unavailable_by_status=dict(collections.Counter(v['status'] for v in r if v['authorized'] is None)))
        rep['blocks'][k]=dict(reasons=z['reasons'],support=q.get('support'),counts=counts)
    R.confirm_or_write(folder/'REPORT.json',rep)
    R.confirm_or_write(folder/'EVAL_LOCK.json',dict(binding=eb,files=files,report=R.sha(folder/'REPORT.json')))
    return dict(status=mode,report=str(folder/'REPORT.json'),sha256=R.sha(folder/'EVAL_LOCK.json'))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['plan','capture','local','reference'])
    p.add_argument('root',type=Path);p.add_argument('--profile',choices=['smoke','pilot'],default='smoke')
    p.add_argument('--limit',type=int);p.add_argument('--lock')
    a=p.parse_args();a.root.mkdir(parents=True,exist_ok=True)
    with (a.root/'.mutex').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.phase=='plan':out=capture_all(a.root,'plan')
        elif a.phase=='capture':out=capture_all(a.root,a.profile,a.limit)
        else:out=evaluate_all(a.root,a.profile,a.lock,a.phase=='reference')
    print(json.dumps(out))
