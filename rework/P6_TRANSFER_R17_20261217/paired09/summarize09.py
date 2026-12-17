"""Paired descriptive comparisons with whole-world stratified bootstrap."""
from stability import *
from collections import Counter,defaultdict
import csv
def compare(x,y):
    require(x in ('POS','NEG','M0',None) and y in ('POS','NEG','M0',None),'HOLD_ACTION')
    if x is None or y is None:return 'unknown'
    if x==y:return 'both_abstain' if x=='M0' else 'same_sign'
    if 'M0' in (x,y):return 'one_only'
    return 'opposite'
def counts(pairs):
    c=Counter(compare(x,y) for x,y in pairs)
    return {k:c[k] for k in ('both_abstain','same_sign','opposite','one_only','unknown')}
def contrasts(x):
    require(len(x)==11 and all(len(d)==2 for d in x),'HOLD_DIM')
    return dict(redraw=counts((x[i][s],x[j][s]) for i,j in itertools.combinations(range(10),2) for s in range(2)),
                swap=counts((x[0][s],x[10][s]) for s in range(2)),
                reseed=counts((x[j][0],x[j][1]) for j in range(10)),
                redraw_reseed=counts((x[i][s],x[j][1-s]) for i,j in itertools.combinations(range(10),2) for s in range(2)))
def write(path,rows):
    with path.open('x',newline='') as f:
        a=csv.DictWriter(f,fieldnames=rows[0].keys());a.writeheader();a.writerows(rows)
def read_results(root,expected):
    require(R.sha(root/'LOCK.json')==expected,'HOLD_LOCK')
    lock=R.read(root/'LOCK.json');m=R.read(root/'design.json')
    require(R.json_hash(m)==lock['binding'] and m['protocol']==PROTOCOL and m['code']==R.sha(D/'stability.py'),'HOLD_DESIGN')
    require(set(lock['files'])=={name(*j) for j in jobs()},'HOLD_JOBS')
    for sc,w in jobs():
        k=name(sc,w);p=root/(k+'.json')
        require(R.sha(p)==lock['files'][k],'HOLD_FILE')
        blocks=R.receipt(p,lock['binding'],k)
        require([(b['fold'],b['budget']) for b in blocks]==list(itertools.product(range(5),(10,20))),'HOLD_BLOCKS')
        for b in blocks:
            yield sc,w,b
def summarize(root,expected,out):
    comparisons=defaultdict(Counter);freq=[];qc=Counter()
    for sc,w,b in read_results(root,expected):
        budget=b['budget'];draws=b['draws']
        require([x['index'] for x in draws]==list(range(11)),'HOLD_INDEX')
        qc['blocks']+=1
        qc['duplicate_redraws']+=10-len({tuple(x['validation']) for x in draws[:10]})
        require(len(set(draws[0]['validation'])^set(draws[10]['validation']))==4,'HOLD_SWAP')
        for draw in draws:
            require(len(draw['validation'])==budget*9//10 and draw['dev_events']==budget//2,'HOLD_SIZE')
            require(len(draw['rows'])==4 and {(r['arm'],r['direction']) for r in draw['rows']}==set(itertools.product(ARMS,R.DIRECTIONS)),'HOLD_ROWS')
            qc['fits']+=4;qc['low_support']+=int(draw['pairs']<10)
            for r in draw['rows']:
                qc['errors']+=int(r['error'] is not None)
                qc['invalid_decisions']+=r['actions'].count(None)
                require((r['actions']==[None,None])==(r['error'] is not None or draw['pairs']<10),'HOLD_UNKNOWN')
                require(set(r['actions'])!={'POS','NEG'},'HOLD_RESEED_SIGN')
        for arm,di in itertools.product(ARMS,R.DIRECTIONS):
            x=[next(r['actions'] for r in d['rows'] if (r['arm'],r['direction'])==(arm,di)) for d in draws]
            for key,val in contrasts(x).items():
                comparisons[sc,w,budget,arm,di,key].update(val)
            for seed in range(2):
                c=Counter(a[seed] for a in x[:10])
                freq.append(dict(scenario=sc,world=w,budget=budget,fold=b['fold'],arm=arm,direction=di,seed=seed,
                     authorized=c['POS']+c['NEG'],positive=c['POS'],negative=c['NEG'],unknown=c[None]))
    world=[dict(zip(('scenario','world','budget','arm','direction','contrast'),k),**v) for k,v in sorted(comparisons.items())]
    pooled=[]
    for sc,di,b,arm,method in itertools.product(['ALL',*R.SCENARIOS],['BOTH',*R.DIRECTIONS],(10,20),ARMS,('redraw','swap','reseed','redraw_reseed')):
        c=Counter()
        for s in (R.SCENARIOS if sc=='ALL' else [sc]):
            for w in DESIGN['worlds']:
                for d in (R.DIRECTIONS if di=='BOTH' else [di]):c.update(comparisons[s,w,b,arm,d,method])
        both=c['same_sign']+c['opposite'];union=both+c['one_only'];known=sum(c.values())-c['unknown']
        pooled.append(dict(scenario=sc,direction=di,budget=b,arm=arm,contrast=method,**c,known=known,union=union,
            both_over_union=both/union if union else None,one_over_known=c['one_only']/known if known else None,
            same_sign_over_union=c['same_sign']/union if union else None,
            repeat_after_authorization=2*both/(2*both+c['one_only']) if union else None))
    # Equal numbers of whole worlds sampled per scenario. Retain all folds and directions jointly.
    rng=R.rng('R09_descriptive_cluster_intervals_v1')
    idx=rng.integers(0,20,(4,4000,20))
    intervals=[]
    for b,arm in itertools.product((10,20),ARMS):
        rates={}
        for method in ('redraw','swap','reseed'):
            arr=[]
            for s in R.SCENARIOS:
                v=[]
                for w in DESIGN['worlds']:
                    c=sum((comparisons[s,w,b,arm,d,method] for d in R.DIRECTIONS),Counter())
                    v.append([c['same_sign']+c['opposite'],c['one_only'],sum(c.values())-c['unknown']])
                arr.append(v)
            a=np.array(arr);boot=sum(a[j][idx[j]].sum(axis=1) for j in range(4))
            for metric,z in [('both_over_union',boot[:,0]/(boot[:,0]+boot[:,1])),('one_over_known',boot[:,1]/boot[:,2])]:
                rates[method,metric]=z
        rates['redraw_minus_reseed','one_over_known']=rates['redraw','one_over_known']-rates['reseed','one_over_known']
        for (method,metric),z in rates.items():
            low,high=np.quantile(z,[.025,.975])
            intervals.append(dict(budget=b,arm=arm,contrast=method,metric=metric,low=low,high=high))
    out.mkdir(parents=True,exist_ok=False)
    for n,r in [('comparisons',pooled),('by_world',world),('frequency',freq),('intervals',intervals)]:write(out/(n+'.csv'),r)
    R.publish(out/'audit.json',dict(lock=expected,code=R.sha(__file__),qc=dict(qc),tables={p.name:R.sha(p) for p in out.glob('*.csv')}))
    print(qc)
if __name__=='__main__':summarize(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
