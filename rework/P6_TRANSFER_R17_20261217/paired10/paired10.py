"""Descriptive percentile intervals by resampling worlds within scenarios."""
from score10 import *
def intervals(folder):
    receipt=R.read(folder/'receipt.json')
    require(R.sha(folder/'rows.csv')==receipt['files']['rows.csv'],'HOLD_ROWS')
    with (folder/'rows.csv').open() as fp:rows=list(csv.DictReader(fp))
    def key(r):return tuple(r[k] for k in ('scenario','world','fold','direction','arm','budget'))
    base0={key(r):r for r in rows if r['rule']=='SINGLE'}
    require(len(rows)==12800 and len(base0)==3200,'HOLD_REGISTRY')
    rng=R.rng('R10_stratified_world_bootstrap')
    idx=rng.integers(0,20,(4,5000,20))
    out=[]
    for arm,b,rule in itertools.product(ARMS,('10','20'),RULES):
        ds=collections.defaultdict(list)
        for r in rows:
            if (r['arm'],r['budget'],r['rule'])!=(arm,b,rule):continue
            s=base0[key(r)]
            require(r['c0']==s['c0'],'HOLD_COMPARATOR')
            if r['delta'] and s['delta']:
                x=float(r['delta']);y=float(s['delta'])
                require((r['action']!='M0' or x==0.) and int(r['joint'])==int(x<=-.02),'HOLD_JOINT')
                ds[r['scenario'],int(r['world'])].append([x,x-y,float(r['first_delta'])-x])
        require(len(ds)==80,'HOLD_MISSING_WORLD')
        v=np.array([[np.mean(ds[sc,w],axis=0) for w in SPEC['worlds']] for sc in R.SCENARIOS])
        sims=sum(v[j][idx[j]].mean(axis=1) for j in range(4))/4
        for j,metric_name in enumerate(['vs_target','vs_single','first_minus_ensemble']):
            lo,hi=np.quantile(sims[:,j],[.025,.975])
            out.append(dict(arm=arm,budget=b,rule=rule,metric=metric_name,mean=v[:,:,j].mean(),low=lo,high=hi))
    return out
if __name__=='__main__':write(Path(sys.argv[2]),intervals(Path(sys.argv[1])))
