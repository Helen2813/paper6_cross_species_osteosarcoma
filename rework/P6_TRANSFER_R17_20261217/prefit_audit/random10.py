from chance import *
import numpy as np
from statistics import mean
r=root/'P6_ICGC_R10_VOTE'
sys.path.insert(0,str(r))
import score10 as s
bank=s.read_all(r/'bank','9f23f3191d28e62724b5770a9d5971b134ad00902224bb03319f7a2d8eb65d15')
groups=defaultdict(list)
for (sc,w),blocks in bank.items():
 d=s.data_for(sc,w)
 for rec in blocks:
    z=rec['task']
    t,e=d[2:4]
    po,te=z['pool'],z['test']
    support=s.R.H.evaluation_support(t[po],e[po],t[te],e[te])
    for x in s.score(d,rec,False):
        key=(sc,x['budget'],x['arm'],x['direction'],x['rule'])
        if x['delta'] is None:
            groups[key].append(None)
            continue
        q=next(v for v in rec['rows'] if (v['arm'],v['direction'])==key[2:4])
        draws=q['draws'][:1] if x['rule']=='SINGLE' else q['draws']
        if any(not v['raw'] or v['sd']<=1e-12 for v in draws):
            groups[key].append(None)
            continue
        pred=np.mean([(np.array(v['raw'])-v['mu'])/v['sd'] for v in draws],axis=0) if len(draws)>1 else np.array(draws[0]['raw'])
        u=[s.R.H.uno_on_support(support,sign*pred)-x['c0'] for sign in [1,-1]]
        groups[key].append((x['action'],x['delta'],*u))
def describe(key,items):
    p=[x for x in items if x]
    n=len(p)
    rates=[sum(x[0]==a for x in p)/n for a in ['POS','NEG']]
    return dict(zip(['scenario','budget','arm','direction','rule'],key),planned=len(items),known=n,
        allowed=sum(x[0]!='M0' for x in p),actual=mean(x[1] for x in p),never=0,
        random=sum(rates[i]*mean(x[i+2] for x in p) for i in range(2)),
        loss=mean(x[1]<=-.02 for x in p),random_loss=sum(rates[i]*mean(x[i+2]<=-.02 for x in p) for i in range(2)))
check(len(groups)==128 and all(len(v)==100 for v in groups.values()))
detail=[describe(k,v) for k,v in groups.items()]
save('random10.csv',detail)
out=[]
for k in sorted(set((v['budget'],v['arm'],v['rule']) for v in detail)):
    p=[v for v in detail if (v['budget'],v['arm'],v['rule'])==k]
    n=sum(v['known'] for v in p)
    out.append(dict(budget=k[0],arm=k[1],rule=k[2],known=n,allowed=sum(v['allowed'] for v in p),**{j:sum(v[j]*v['known'] for v in p)/n for j in ('actual','never','random','loss','random_loss')}))
save('summary10.csv',out)
