from pathlib import Path
from collections import defaultdict,Counter
import csv,sys,json,math
root=Path(sys.argv[1]).resolve()
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(name,rows):
    with open(name,'x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def check(x):
    if not x:raise ValueError('Input or replay mismatch')
def stats(a,b,c,d):
    n=a+b+c+d
    exp=(a+b)*(a+c)/n
    den=(2*a+b+c)-2*exp
    return dict(n=n,both=a,left=a+b,right=a+c,expected=exp,kappa=2*(a-exp)/den if den else None,
        repeat=2*a/(2*a+b+c) if 2*a+b+c else None,base=(2*a+b+c)/(2*n))
out=[]
r8=read(root/'P6_ICGC_R08_SPLIT/local/rows.csv')
check(len(r8)==6400)
for arm in ('WEIGHTED','STRUCTURAL_ALL'):
 for budget in ('10','20'):
    pairs=defaultdict(dict)
    for x in r8:
        if (x['arm'],x['budget'])==(arm,budget):
            pairs[tuple(x[k] for k in ('scenario','world','fold','direction'))][x['split']]=x['action']
    check(len(pairs)==800 and all(len(v)==2 for v in pairs.values()))
    p=[(v['ONE_HALF'],v['ONE_THIRD']) for v in pairs.values() if all(v.values())]
    counts=Counter((i!='M0',j!='M0') for i,j in p)
    if p:out.append(dict(stage='R08',arm=arm,budget=budget,contrast='half_third',unknown=800-len(p),**stats(*(counts[i] for i in [(1,1),(1,0),(0,1),(0,0)]))))
    else:out.append(dict(stage='R08',arm=arm,budget=budget,contrast='half_third',unknown=800,n=0))
for x in read(root/'P6_ICGC_R09_STABILITY/report/comparisons.csv'):
 if x['scenario']=='ALL' and x['direction']=='BOTH':
    a=int(x['same_sign'])+int(x['opposite'])
    h=int(x['one_only'])/2
    out.append(dict(stage='R09',arm=x['arm'],budget=x['budget'],contrast=x['contrast'],unknown=x['unknown'],**stats(a,h,h,int(x['both_abstain']))))
save('agreement.csv',out)
r6=json.loads((root/'rows.json').read_text())
c=Counter((x['group'].split('|')[0],x['world']) for x in r6 if x['raw_uno'] is None)
save('missing06.csv',[dict(signal=k[0],world=k[1],missing=v) for k,v in c.items()])
expected={(g,w) for g in json.loads((root/'SUMMARY.json').read_text())['groups'] for w in range(7000,7100)}
seen={(x['group'],x['world']) for x in r6}
check(len(r6)==len(seen) and expected-seen=={('0|10|RIDGE_ALL',7023)} and not seen-expected)
save('absent06.csv',[dict(group=g,world=w) for g,w in expected-seen])
