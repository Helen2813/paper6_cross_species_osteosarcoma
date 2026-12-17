"""Verify the entire external prediction lock before held-out scoring."""
from split08 import *
from p6_clinical_models import strict_train_c
import csv,math,statistics as st,collections
def gate_info(t,e,v):
    _,n=strict_train_c(t[v],e[v],np.arange(len(v),dtype=float))
    return n, n>=10 and sum(e[v])>=2
def evaluate(z,data,rows,official):
    local,args,_=base.slices(data,z)
    t,e=data[2:4];te=z['test'];po=z['pool']
    s=R.H.evaluation_support(t[po],e[po],t[te],e[te]);sr=R.E.support_report(s)
    ok=s.status=='PASS' and sr['pairs']>=10 and sr['distinct_earlier_events']>=2
    if official and ok:
        api,S=R.E.official_api()
        train,test=[S.from_arrays(e[u].astype(bool),t[u]) for u in (po,te)]
    def uno(v):
        if not ok or v is None:return None
        value=R.H.uno_on_support(s,v)
        if official:
            ref=float(api(train,test,np.array(v),tau=s.tau,tied_tol=R.H.TOL)[0])
            require(abs(value-ref)<=1e-12,'HOLD_UNO')
            return ref
        return value
    expected=set(itertools.product(ARMS,R.DIRECTIONS,base.SPLITS))
    require(len(rows)==8 and {(r['arm'],r['direction'],r['split']) for r in rows}==expected,'HOLD_ROWS')
    out=[];checks={}
    for r in rows:
        split=r['split'];arm=r['arm'];di=r['direction']
        v=base.split_task(local,args[3],split)['gate_validation']
        require(v==r['va'] and r['dev']==sorted(set(local['train'])-set(v)),'HOLD_SCOPE')
        require(checks.setdefault((arm,di),r['baseline'])==r['baseline'],'HOLD_BASELINE')
        pairs,valid=gate_info(args[2],args[3],v)
        raw=uno(r['raw']);c0=uno(r['baseline']['pred']);dec=r['decision']
        if dec:
            require(valid==(dec['status']=='EVALUABLE_VALIDATION_GATE') and dec['comparable_pairs']==pairs,'HOLD_GATE')
        act=dec['action'] if dec and valid else None
        auth=None if act is None else int(act!='M0')
        cg=None
        if act is not None and c0 is not None and raw is not None:
            cg=c0 if not auth else raw if act=='POS' else uno(-np.array(r['raw']))
        out.append(dict(arm=arm,direction=di,split=split,dev_n=len(r['dev']),dev_events=r['dev_events'],validation_n=len(v),
            pairs=pairs,eligible=int(valid),dev_error=r['error'],baseline_error=r['baseline']['error'],
            test_supported=int(ok),raw=raw,baseline=c0,action=act,authorized=auth,gated=cg,utility=None if cg is None else cg-c0))
    return out
def mean(v):return st.mean(v) if v else None
def aggregate(rows):
    by=collections.defaultdict(list)
    for r in rows:by[r['scenario'],r['budget'],r['arm'],r['direction']].append(r)
    results=[]
    for keys,group in sorted(by.items()):
        out=dict(zip(('scenario','budget','arm','direction'),keys))
        lookup={(x['world'],x['fold'],x['split']):x for x in group}
        require(len(lookup)==len(group)==200,'HOLD_SUMMARY_ROSTER')
        for split,prefix in zip(base.SPLITS,('half','third')):
            sub=[r for r in group if r['split']==split]
            for k in ('eligible','test_supported','authorized','dev_n','dev_events','raw','utility'):
                vals=[x[k] for x in sub if x[k] is not None]
                out[prefix+'_'+k+'_n']=len(vals)
                out[prefix+'_'+k]=sum(vals) if k in ('eligible','test_supported','authorized') else mean(vals)
            for field in ['dev_error','baseline_error']:out[prefix+'_'+field]=sum(x[field]!=None for x in sub)
        for metric in ('raw','utility','eligible'):
            worlds=[];count=0
            for w in DESIGN['worlds']:
                differences=[]
                for f in range(5):
                    h,t=[lookup[w,f,k][metric] for k in base.SPLITS]
                    if h is not None and t is not None:differences.append(h-t)
                if differences:worlds.append(mean(differences));count+=len(differences)
            out.update({metric+'_paired_folds':count,metric+'_worlds':len(worlds),metric+'_diff':mean(worlds),
                metric+'_mcse':st.stdev(worlds)/math.sqrt(len(worlds)) if len(worlds)>1 else None})
        results.append(out)
    return results
def write_table(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def run(root,expected,output,official=False,replay=False):
    if official:R.E.official_api()
    lock=root/'LOCK.json'
    require(R.sha(lock)==expected,'HOLD_EXTERNAL_DIGEST')
    m=R.read(root/'design.json');binding=R.json_hash(m);l=R.read(lock)
    require(m['design']==DESIGN and binding==l['binding'] and (replay or m==manifest()),'HOLD_MANIFEST')
    require(set(l['files'])=={name(*x) for x in jobs()},'HOLD_ROSTER')
    if replay:
        # Rescore on a distinct host, with locked code and exact synthetic input digest.
        here=manifest()
        require(all(here[k]==m[k] for k in ('files','engine')),'HOLD_SOURCE')
    all_data={}
    for sc,w in jobs():
        k=name(sc,w);p=root/(k+'.json')
        require(R.sha(p)==l['files'][k],'HOLD_FILE')
        all_data[sc,w]=R.receipt(p,binding,k)
    rows=[]
    for (sc,w),payload in all_data.items():
        data=data_for(sc,w);require(base.validate(data)==payload['data'],'HOLD_WORLD')
        require(len(payload['blocks'])==10,'HOLD_BLOCKS')
        for b,(fold,budget) in zip(payload['blocks'],itertools.product(DESIGN['folds'],DESIGN['budgets'])):
            z=task(data,sc,w,fold,budget)
            require(z==b['task'],'HOLD_TASK')
            for x in evaluate(z,data,b['rows'],official):
                rows.append(dict(scenario=sc,world=w,fold=fold,budget=budget,**x))
    summary=aggregate(rows)
    output.mkdir(exist_ok=False,parents=True)
    write_table(output/'rows.csv',rows);write_table(output/'summary.csv',summary)
    R.publish(output/'receipt.json',dict(status='REFERENCE_VERIFIED' if official else 'LOCAL_ONLY',lock=expected,env=R.environment(),code=R.sha(__file__),rows=len(rows),summary=len(summary),sha256={n:R.sha(output/n) for n in ('rows.csv','summary.csv')}))
if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),'--official' in sys.argv,'--replay' in sys.argv)
