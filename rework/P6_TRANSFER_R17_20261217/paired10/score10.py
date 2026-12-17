"""Post-lock paired analysis. Output paths must be new."""
from vote10 import *
import csv,math,statistics as st,collections
def mean(x):return st.mean(x) if x else None
def write(p,rows):
    with p.open('x',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read_all(root,digest):
    require(R.sha(root/'LOCK.json')==digest,'HOLD_EXTERNAL_DIGEST')
    lock=R.read(root/'LOCK.json');m=R.read(root/'design.json');here=design()
    require(lock['binding']==R.json_hash(m) and all(m[k]==here[k] for k in ['protocol','code','engine']),'HOLD_DESIGN')
    require(set(lock['files'])=={name(*x) for x in roster()},'HOLD_ROSTER')
    data={}
    for sc,w in roster():
        k=name(sc,w);p=root/(k+'.json')
        require(R.sha(p)==lock['files'][k],'HOLD_WORLD_HASH')
        payload=R.receipt(p,lock['binding'],k);d=data_for(sc,w)
        require(payload['data']==base.validate(d) and len(payload['blocks'])==10,'HOLD_INPUT')
        for rec,(f,b) in zip(payload['blocks'],itertools.product(range(5),(10,20))):
            z=task(d,sc,w,f,b);local,args,_=base.slices(d,z)
            require(z==rec['task'] and rec['splits']==partitions(local,args[3])[:10],'HOLD_SPLIT')
            require(len(rec['rows'])==4 and {(q['arm'],q['direction']) for q in rec['rows']}==set(itertools.product(ARMS,R.DIRECTIONS)),'HOLD_ARM')
            for q in rec['rows']:
                require(q['policies']=={r:decision(q['draws'],r) for r in RULES},'HOLD_DECISION')
        data[sc,w]=payload['blocks']
    return data
def score(d,rec,official):
    t,e=d[2:4];z=rec['task'];te=z['test'];po=z['pool']
    s=R.H.evaluation_support(t[po],e[po],t[te],e[te]);sr=R.E.support_report(s)
    ok=s.status=='PASS' and sr['pairs']>=10 and sr['distinct_earlier_events']>=2
    if official and ok:
        api,S=R.E.official_api()
        train,test=[S.from_arrays(e[u].astype(bool),t[u]) for u in (po,te)]
    def uno(v):
        if v is None or not ok:return None
        val=R.H.uno_on_support(s,v)
        if official:
            ref=float(api(train,test,np.array(v),tau=s.tau,tied_tol=R.H.TOL)[0])
            require(abs(val-ref)<=1e-12,'HOLD_UNO')
            return ref
        return val
    for q in rec['rows']:
        c0=uno(q['baseline'])
        for rule in RULES:
            p=q['policies'][rule];a=p['action']
            allow=None if a is None else int(a!='M0')
            c=c0 if a=='M0' else uno(p['pred'])
            first=c0 if a=='M0' else uno(p['first'])
            delta=None if c0 is None or c is None else c-c0
            j=None if allow is None or (allow and delta is None) else int(allow and delta<=-.02)
            yield dict(fold=z['fold'],budget=z['budget'],arm=q['arm'],direction=q['direction'],rule=rule,
                       action=a,authorized=allow,joint=j,support=int(ok),baseline_error=q['base_error'],c0=c0,c=c,delta=delta,
                       first_delta=None if c0 is None or first is None else first-c0,
                       votes_pos=sum(r['action']=='POS' for r in q['draws']),votes_neg=sum(r['action']=='NEG' for r in q['draws']))
def metric(rows):
    a=[r for r in rows if r['authorized']==1];v=[r for r in a if r['delta'] is not None]
    j=sum(r['joint']==1 for r in rows);m=sum(r['joint'] is None for r in rows)
    known=[r for r in rows if r['delta'] is not None]
    return dict(planned=len(rows),valid=sum(r['authorized'] is not None for r in rows),allowed=len(a),allowed_scored=len(v),
        losses=j,gains=sum(r['delta']>=.02 for r in v),conditional_loss=j/len(v) if v else None,
        joint_min=j/len(rows),joint_max=(j+m)/len(rows),available=len(known),
        delta=mean([r['delta'] for r in known]),first_delta=mean([r['first_delta'] for r in known]),
        harm_first=sum(r['first_delta']<=-.02 for r in v),mean_allowed=mean([r['delta'] for r in v]))
def paired(rr,ref):
    key=lambda r:(r['scenario'],r['world'],r['direction'],r['fold'])
    rp={key(x):x for x in ref}
    groups=collections.defaultdict(list);worlds=collections.defaultdict(list)
    for r in rr:
        x=rp[key(r)]
        if x['delta'] is None or r['delta'] is None:continue
        groups[r['scenario'],r['direction']].append((r,x))
        worlds[r['scenario'],r['world']].append((r['delta'],x['delta']))
    eff=[mean([a-b for a,b in values]) for values in worlds.values()]
    totals=[0.]*4;matched=0
    for pairs in groups.values():
        acts=[[row[j]['delta'] for row in pairs if row[j]['authorized']] for j in (0,1)]
        size=min(map(len,acts));matched+=size
        if size:
            for j,x in enumerate(acts):
                totals[j]+=size*sum(d<=-.02 for d in x)/len(x)
                totals[2+j]+=size*mean(x)
    return dict(worlds=len(eff),paired_n=sum(map(len,groups.values())),paired_world_delta_vs_single=mean(eff),
        matched_allowed=matched,expected_loss_rule=totals[0],expected_loss_single=totals[1],
        matched_delta_per_auth_rule=totals[2]/matched if matched else None,matched_delta_per_auth_single=totals[3]/matched if matched else None)
def run(root,digest,out,official=False):
    inputs=read_all(root,digest)
    if official:R.E.official_api()
    rows=[];summary=[];errors=0
    for (sc,w),blocks in inputs.items():
        d=data_for(sc,w)
        for b in blocks:
            errors+=sum(r['error'] is not None for q in b['rows'] for r in q['draws'])
            rows.extend(dict(scenario=sc,world=w,**x) for x in score(d,b,official))
    require(len(rows)==12800,'HOLD_LEDGER')
    for sc,di,b,a in itertools.product(['ALL',*R.SCENARIOS],['BOTH',*R.DIRECTIONS],(10,20),ARMS):
        v=[r for r in rows if (sc=='ALL' or r['scenario']==sc) and (di=='BOTH' or r['direction']==di) and r['budget']==b and r['arm']==a]
        ref=[r for r in v if r['rule']=='SINGLE']
        for rule in RULES:
            rr=[r for r in v if r['rule']==rule]
            summary.append(dict(scenario=sc,direction=di,budget=b,arm=a,rule=rule,**metric(rr),**paired(rr,ref)))
    out.mkdir(parents=True,exist_ok=False)
    write(out/'rows.csv',rows);write(out/'summary.csv',summary)
    R.publish(out/'receipt.json',dict(status='REFERENCE_VERIFIED' if official else 'LOCAL_ONLY',digest=digest,env=R.environment(),code=R.sha(__file__),
        dev_failures=errors,baseline_failures=sum(bool(x['baseline_error']) for x in rows if x['rule']=='SINGLE'),
        files={k:R.sha(out/k) for k in ('rows.csv','summary.csv')}))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),'--official' in sys.argv)
