"""Synthetic R09 reader extension. No fitting or policy changes in source files."""
from p3b import A, SRC, GRID, REG, verified_inputs, require, read, write_new
import sys

def contrast(x,y,n):
    h,m=x
    k,q=y
    require(type(n)==int and n>0 and all(type(v)==int and v>=0 for v in (h,m,k,q))
            and h+m<=n and k+q<=n,'BAD_COUNTS')
    low,high=k-h-m,k+q-h
    return dict(lower=low/n,upper=high/n,direction='UP' if low>0 else 'DOWN' if high<0 else
                'EXACT_ZERO' if low==high==0 else 'UNRESOLVED')

def target(t,data):
    require(t in SRC and set(data)==set(SRC[t]),'BAD_SOURCES')
    counts={}
    for s,rows in data.items():
        require(len(rows)==100 and {(r['rep'],r['fold'],r['budget']) for r in rows}==GRID,'BAD_GRID')
        counts[s]={b:dict(harm=0,unknown_gate=0,authorized_missing=0,authorized=0,abstain=0) for b in (10,40)}
        for r in rows:
            require(r['target']==t and r['sources']==[s] and r['arm']=='SINGLE' and r['null_id'] is None,'BAD_PAIR')
            v=A.derive(r)
            a,j=v['A'],v['J']
            c=counts[s][r['budget']]
            c['harm']+=int(j==1)
            c['unknown_gate']+=int(a is None)
            c['authorized_missing']+=int(a==1 and j is None)
            c['authorized']+=int(a==1)
            c['abstain']+=int(a==0)
    def total(b):
        return tuple(sum(sum(x[b][k] for k in keys) for x in counts.values())
                     for keys in [('harm',),('unknown_gate','authorized_missing')])
    n=len(data)*50
    return dict(n_per_budget=n,pairs=counts,**contrast(total(10),total(40),n))

def overall(d):
    require(set(d)==set(SRC),'BAD_TARGETS')
    lo=sum(x['lower'] for x in d.values())/9
    hi=sum(x['upper'] for x in d.values())/9
    p=sum(x['direction']=='UP' for x in d.values())
    n=sum(x['direction']=='DOWN' for x in d.values())
    return dict(up=p,down=n,lower=lo,upper=hi,
        descriptive='UP' if p>=8 and lo>1e-12 else 'DOWN' if n>=8 and hi< -1e-12 else 'INCONCLUSIVE')
if __name__=='__main__':
    _,g,path,out=sys.argv
    entries=read(path)
    require(g in REG and set(entries)==set(SRC),'BAD_MANIFEST')
    d={t:target(t,verified_inputs(t,g,entries[t])) for t in SRC}
    write_new(out,dict(synthetic_only=True,clinical_authorization=False,regime=g,
        targets=d,summary=overall(d),masters={t:v['sha256'] for t,v in entries.items()}))
