from pathlib import Path
import design as d,numpy as np,registry,json,report,sys
import P6_06B_SIM_EVAL_CONTRACT_r01 as h
from report import check
def validate(n):
    if n>800:
        import extend
    z,t,e=d.cohort(n,0)
    x=d.predictors(z,0,False)
    groups=d.groups(e)
    vals,q=d.evaluate(t,e,groups,x)
    names=['SIM%04d'%i for i in range(n)]
    diffs=[]
    for r in range(10):
        for k,te in enumerate(registry.stratified(names,dict(zip(names,e)),5,registry.derive('PDAC_58','outer',r))):
            check([int(a[3:]) for a in te]==np.flatnonzero(groups[r]==k).tolist())
    for f in [0,6,12,18,24,25,31,37,43,49]:
        test=groups[f//5]==f%5
        sup=h.evaluation_support(t[~test],e[~test],t[test],e[test])
        check(sup.status=='PASS' and q[f].tolist()==[len(sup.i),len(set(sup.i))])
        for k in range(x.shape[1]):
            diffs.append(abs(vals[f,k]-h.uno_on_support(sup,x[test,k])))
    check(max(diffs)<1e-12)
    print(n,len(diffs),max(diffs),flush=True)
def compare(src):
    for start,filename in [(0,'fixed'),(2000,'calibration')]:
        v,s,q,ok=report.load(Path('bank'),58,start)
        orig=json.loads((src/(filename+'.json')).read_bytes())['results']
        worst=0.
        for j,row in enumerate(orig):
            check(row['id']==start+j and int(((q[j,:,0]<10)|(q[j,:,1]<2)).sum())==row['failed'])
            if ok[j]:
                ix=slice(None) if not start else [1,7,13,19]
                worst=max(worst,float(np.max(abs(np.array(row['delta'])[ix]-v[j]))))
                check(np.array_equal(np.array(row['sign'])[ix],s[j]))
        check(worst<1e-12)
        print(filename,len(orig),worst,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:compare(Path(sys.argv[1]))
    for n in d.SIZES+[1600,3200]:validate(n)
