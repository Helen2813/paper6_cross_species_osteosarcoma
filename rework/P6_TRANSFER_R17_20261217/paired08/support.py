"""Check the number of strict comparable pairs in the two independent gate splits."""
from runner import *
from p6_clinical_models import strict_train_c
def count(data,z):
    local,args,_=slices(data,z)
    t,e=args[2:4]
    out={}
    for l in SPLITS:
        v=split_task(local,e,l)['gate_validation']
        _,pairs=strict_train_c(t[v],e[v],np.arange(len(v),dtype=float))
        out[l]=dict(n=len(v),events=int(e[v].sum()),pairs=int(pairs),eligible=bool(e[v].sum()>=2 and pairs>=10))
    return out
if __name__=='__main__':
    data=fixture();validate(data)
    rows={z['key']:count(data,z) for z in plan(data,'plan') if not z['reasons']}
    summary={}
    for pop in R.POPS:
        for budget in (10,20,'FULL_POOL'):
            sub=[v for k,v in rows.items() if k.startswith(pop+'_R') and k.endswith('_B'+str(budget))]
            summary[pop+'_'+str(budget)]=dict(allocated=len(sub),**{l:sum(x[l]['eligible'] for x in sub) for l in SPLITS})
    print(json.dumps(dict(summary=summary,pilot=rows['PDAC_58_R00_F0_B10'],details=rows),indent=2))
