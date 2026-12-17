import csv,math,json,sys,statistics as st
from pathlib import Path
import numpy as np
import evaluate as ev,capture as c,train15 as tr,worlds,truth,protocol as p
from p6_clinical_core import require,array_hash
def read(root,label):
    return ev.get(root/(label+'.json'),(root/(label+'.sha256')).read_text().strip())
def fixed(root):
    x,y=read(root,'fixed'),read(root,'calibration')
    require(x['grid']==y['grid'] and x['nominal_tau']==y['nominal_tau'],'GRID')
    for a,start in [(x,0),(y,2000)]:
        require([r['id'] for r in a['results']]==list(range(start,start+2000)),'BANK')
    test=[v for v in x['results'] if v['failed']==0]
    cal=[v for v in y['results'] if v['failed']==0]
    report=[]
    for j,(base,rho,d) in enumerate(x['grid']):
        ix=x['grid'].index([base,rho,0.])
        null=sorted(abs(v['delta'][ix]) for v in cal)
        cutoff=null[math.ceil(.95*(len(null)+1))-1]
        observed=np.array([v['delta'][j] for v in test])
        signs=np.array([v['sign'][j] for v in test])
        total=len(x['results'])
        row=dict(base=base,residual_rho=rho,nominal_difference=d,planned=total,complete=len(test),
            calibration_complete=len(null),cutoff=cutoff,mean=float(observed.mean()),sd=float(observed.std(ddof=1)))
        for key,mask in [('positive',signs==1),('negative',signs==-1),('inconclusive',signs==0),
                   ('above',observed>cutoff),('below',observed< -cutoff),('either',abs(observed)>cutoff)]:
            n=int(mask.sum())
            row[key+'_n']=n
            for k,m in [('all',total),('complete',len(test))]:
                prob=n/m
                row[key+'_'+k]=prob
                row[key+'_mcse_'+k]=math.sqrt(prob*(1-prob)/m)
        report.append(row)
    return report

def verify(root,label):
    folder=root/label
    lock=ev.get(folder/'LOCK.json',(root/(label+'.sha256')).read_text().strip())
    cfg=ev.get(folder/'PLAN.json',lock['plan'])
    require(cfg['synthetic_only'] and not cfg['clinical_authorization'],'SCOPE')
    for f,h in cfg['files'].items():
        require(Path(f).name==f and c.sha((c.D/f).read_bytes())==h,'CODE')
    jobs=tr.schedule(cfg['profile'],cfg['count'])
    require(set(lock['files'])=={tr.name(*k) for k in jobs},'FILES')
    seen={}
    for s,j,i in jobs:
        fname=tr.name(s,j,i)
        rec=ev.get(folder/fname,lock['files'][fname])
        b=rec['block']
        require(rec['file']==fname and c.json_hash(b)==rec['hash'],'BINDING')
        require(len(b['rows'])==4 and {(q['arm'],q['direction'],q['null']) for q in b['rows']}==
                {(a,d,None) for a in c.PRIMARY for d in p.DIRS},'ROWS')
        seen.setdefault((s,j),[]).append(b)
    return seen
def trained(root,label):
    result={}
    for (s,j),blocks in verify(root,label).items():
        data,plans,_,_=worlds.generate(s,j)
        cells=[]
        oracle=[]
        audits=[]
        for i,b in enumerate(blocks):
            z=plans[i]
            require(b['key']==c.task(tr.label(s,j),z) and b['plan']==z and b['test_order']==z['test'],'PLAN')
            ix=[data[4].index(x) for x in z['train']]
            require([array_hash(x[ix]) for x in data[2:4]]==b['train_y'],'TRAIN')
            for row in b['rows']:
                for role,method in [('source','RAW_SOURCE'),('target','TARGET_TRAINED')]:
                    if method in row['predictions']:
                        require(row[role] and not row[role+'_error'] and not row['transform_error'] and
                            len(row['predictions'][method])==len(z['test']) and np.isfinite(row['predictions'][method]).all(),'PRED')
                    else:require(row[role+'_error'] or row['transform_error'],'REASON')
            out,sup=ev.score(data,b)
            audits.append(out)
            for cell in ev.adapt(b,out):
                cells.append(cell)
                vals={r['arm']:truth.concordance(r['population_r'],sup.tau) if sup.tau else None
                      for r in b['rows'] if r['direction']==cell['direction']}
                oracle.append(None if None in vals.values() else vals[c.PRIMARY[0]]-vals[c.PRIMARY[1]])
        diff=[u['uno'][c.PRIMARY[0]]-u['uno'][c.PRIMARY[1]] for u in cells if all(u['uno'][a] is not None for a in c.PRIMARY)]
        result[tr.label(s,j)]=dict(folds=len(blocks),paired=len(diff),
            primary=p.aggregate(cells)[p.SPEC['primary_comparison']] if len(blocks)==50 else None,
            mean_available=st.mean(diff) if diff else None,population_delta=st.mean(oracle) if None not in oracle else None,
            audits=audits,oracle=oracle)
    return result
if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2]=='fixed':
        rows=fixed(root)
        with open(sys.argv[3],'x',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    else:print(c.write(Path(sys.argv[3]),trained(root,sys.argv[2])))
