"""Independent descriptive audit of the paired folds. No model selection."""
from evaluate08 import *
from collections import Counter,defaultdict
def audit(path):
    rr=R.read(path/'receipt.json')
    for k,h in rr['sha256'].items():require(R.sha(path/k)==h,'HOLD_CSV')
    with (path/'rows.csv').open() as f:rows=list(csv.DictReader(f))
    require(len(rows)==6400,'HOLD_COUNT')
    result={}
    for arm,b in itertools.product(ARMS,('10','20')):
        sub=[r for r in rows if r['arm']==arm and r['budget']==b]
        by={(r['scenario'],r['world'],r['fold'],r['direction'],r['split']):r for r in sub}
        require(len(by)==len(sub)==1600,'HOLD_KEYS')
        w=defaultdict(list);c=Counter()
        for key in sorted({k[:-1] for k in by}):
            h,t=[by[key+(lab,)] for lab in base.SPLITS]
            require(h['baseline']==t['baseline'],'HOLD_COMPARATOR')
            c['baseline_errors']+=bool(h['baseline_error'])
            for r,label in [(h,'half'),(t,'third')]:
                c[label+'_dev_errors']+=bool(r['dev_error'])
                c[label+'_eligible']+=int(r['eligible'])
                c[label+'_valid']+=bool(r['action'])
                c[label+'_authorized']+=r['action'] in ('POS','NEG')
                c[label+'_evaluated']+=bool(r['utility'])
                if r['action']=='M0' and r['utility']:require(float(r['utility'])==0,'HOLD_FALLBACK')
            if h['action'] and t['action']:
                c['common_gate']+=1
                c['both_authorize']+=all(r['action']!='M0' for r in [h,t])
                c['both_same_sign']+=h['action']==t['action']!='M0'
                c['half_only']+=h['action']!='M0' and t['action']=='M0'
                c['third_only']+=t['action']!='M0' and h['action']=='M0'
            if h['utility'] and t['utility']:
                c['common_utility']+=1
                w[key[:2]].append(float(h['utility'])-float(t['utility']))
        # Each world has equal weight inside a scenario. No independence assumption across folds.
        summaries={}
        for sc in DESIGN['scenarios']:
            v=[mean(vals) for (s,_),vals in w.items() if s==sc]
            summaries[sc]=dict(worlds=len(v),half_minus_third=mean(v),mcse=st.stdev(v)/math.sqrt(len(v)) if len(v)>1 else None)
        result[arm+'_'+b]=dict(counts=dict(c),paired_direction_average=summaries)
    return result
if __name__=='__main__':print(R.json.dumps(audit(Path(sys.argv[1])),indent=2))
