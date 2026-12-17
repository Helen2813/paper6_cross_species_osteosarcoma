"""Synthetic oracle after locking models. No refitting, no test outcomes."""
import experiment as ex,truth,json,csv,sys
import numpy as np
from pathlib import Path
from p6_clinical_core import require,json_hash
TAU=truth.nominal()
def oracle(v,l,strength):
    v=np.asarray(v)
    common=l*sum(v[:12])
    var=common**2+(1-l*l)*sum(v[:12]**2)+sum(v[12:]**2)
    return truth.concordance(strength*common/np.sqrt(var) if var else 0.,TAU)
def load(root,digest):
    p=root/'LOCK.json'
    require(ex.sha(p)==digest,'LOCK')
    lock=json.loads(p.read_text())
    plan=root/'plan.json'
    require(ex.sha(plan)==lock['plan'],'PLAN')
    cfg=json.loads(plan.read_text())
    require(cfg['code']==ex.spec(cfg['n'])['code'] and cfg['synthetic'],'CODE')
    require(set(lock['files'])=={'sim_%04d.json'%j for j in range(cfg['n'])},'ROSTER')
    res=[]
    for j in range(cfg['n']):
        name='sim_%04d.json'%j
        path=root/name
        require(ex.sha(path)==lock['files'][name],'CHECKPOINT')
        obj=json.loads(path.read_text())
        require(obj['index']==j and obj['binding']==json_hash(obj['models']) and set(obj['models'])==set(ex.SC),'WORLD')
        res.append(obj['models'])
    return res
def details(models):
    for j,world in enumerate(models):
        for sc,(strength,l,_,_) in ex.SC.items():
            rows=world[sc]['rows']
            require(len(rows)==4 and {(x['direction'],x['arm']) for x in rows}=={(d,a) for d in ex.m.r.DIRECTIONS for a in ex.ARMS},'ARMS')
            for d,load in zip(ex.m.r.DIRECTIONS,(l,.45)):
                w,b=[next(v for v in rows if v['direction']==d and v['arm']==a) for a in ex.ARMS]
                r=dict(world=j,scenario=sc,direction=d)
                if any(w['errors']+b['errors']):
                    yield dict(**r,reason=str(w['errors']+b['errors']))
                    continue
                cw,cb,ct=[oracle(x,load,strength) for x in [w['source'],b['source'],w['target']]]
                yield dict(**r,reason='',weighted=cw,equal=cb,target=ct,weight_delta=cw-cb,transfer_delta=cw-ct,
                    warning=w['warn'],corr=w['corr'],harm=cw-ct<=-.02,weight_loss=cw-cb<=-.02,weight_gain=cw-cb>=.02)
def summarize(rows):
    for sc in ex.SC:
        rr=[v for v in rows if v['scenario']==sc]
        by={}
        for r in rr:
            if not r['reason']:by.setdefault(r['world'],[]).append(r)
        pairs=[v for v in by.values() if len(v)==2]
        flat=[r for v in pairs for r in v]
        out=dict(scenario=sc,planned=len(rr),complete_worlds=len(pairs),failed_rows=sum(bool(r['reason']) for r in rr))
        for k in ['weighted','equal','target','weight_delta','transfer_delta','weight_loss','weight_gain','harm','warning']:
            a=[np.mean([r[k] for r in v]) for v in pairs]
            out[k]=float(np.mean(a)) if a else None
            if k.endswith('delta'):out[k+'_mcse']=float(np.std(a,ddof=1)/np.sqrt(len(a))) if len(a)>1 else None
        out['warned']=sum(r['warning'] for r in flat)
        out['harmful']=sum(r['harm'] for r in flat)
        out['both']=sum(r['warning'] and r['harm'] for r in flat)
        yield out
def save(p,rows):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    path=Path(sys.argv[3])
    rows=list(details(load(Path(sys.argv[1]),sys.argv[2])))
    path.mkdir()
    save(path/'details.csv',rows)
    save(path/'summary.csv',list(summarize(rows)))
