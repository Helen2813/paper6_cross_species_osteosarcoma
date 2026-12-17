"""PACA-AU R11. Local-only input verification, split replay and readiness queue. No clinical fitting."""
from pathlib import Path
import argparse,collections,hashlib,json,os,gzip,io,sys,tempfile,zipfile,platform,re
import numpy as np
import registry as reg
from registry import req
D=Path(__file__).resolve().parent
SPEC_HASH='0967957513c0dabd25529a08449313b135b48cabbef2e185f29d8589ff98150f'
PREFIX='P6_ICGC_R11_PAIRED_PREFIT'
POPS=('ALL_CLEAN_70','PDAC_58',reg.AU_STRICT,reg.AU_BOTH)
def sha(b):return hashlib.sha256(b).hexdigest()
def enc(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def digest(obj):return sha(enc(obj))
def spec():
    b=(D/'evidence.json').read_bytes()
    req(sha(b)==SPEC_HASH,'EVIDENCE_CHANGED')
    return json.loads(b)
def atomic(p,b):
    fd,s=tempfile.mkstemp(dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
        os.link(s,p)
    finally:os.unlink(s)
def confirm(p,x):
    b=enc(x)
    if p.exists():req(not p.is_symlink() and p.read_bytes()==b,'CHECKPOINT_CHANGED')
    else:atomic(p,b)
def inventory(root,c):
    candidates=collections.defaultdict(list)
    for d,dirs,files in os.walk(root,followlinks=False):
        if root==Path.home() and Path(d)==root:
            dirs[:]=[s for s in dirs if s.startswith('P6_ICGC_R28_') or s=='P6_R11_INPUTS']
        for name in set(files)&c['pins'].keys():
            p=Path(d)/name
            if not p.is_symlink() and p.is_file():candidates[name].append(p)
    found={};missing=[]
    for n,h in c['pins'].items():
        for p in sorted(candidates[n]):
            if sha(p.read_bytes())==h:found[n]=p;break
        else:missing.append(('HASH_MISMATCH ' if candidates[n] else 'MISSING ')+n)
    if missing:raise ValueError('\n'.join(missing))
    return found
def fetch(paths,c,n):
    b=paths[n].read_bytes();req(sha(b)==c['pins'][n],'INPUT_CHANGED');return b
def replay(paths,c):
    def load(n):return json.loads(fetch(paths,c,n))
    raw=load('LOCAL_PROFILE_EVIDENCE.json')
    strata={reg.key(s,reg.STRAT):s['stratum_id'] for s in c['strata']}
    req(len(raw)==736,'PROFILE_COUNT')
    pairs,ids=reg.paired_roster(raw,strata)
    req(len(pairs)==71 and pairs==load('LOCAL_PAIR_ROSTER.json'),'PAIR_REPLAY')
    clean=[r for r in pairs if r['clean']]
    req(all(r['donor'] and r['time']>0 and r['event'] in (0,1) for r in clean),'ENDPOINT')
    pd=[r for r in clean if r['pdac']]
    for r in raw:
        if r['project']=='PACA-AU' and r['donor'] in {q['donor'] for q in clean} and r['primary_label']:
            if r['endpoint_flag'] in ('death_positive','alive_positive'):
                req((r['endpoint_flag']=='death_positive')==(r['vital_status'].strip().lower()=='deceased'),'ENDPOINT_FLAG')
    sub=load('LOCAL_SOURCE_STRATA.json');strict=sub['au_strict'];both=sub['au_both_reported']
    req(len(set(strict))==len(strict)==52 and len(set(both))==len(both)==45 and set(both)<=set(strict)<={r['donor'] for r in pd},'SUBSETS')
    groups=dict(zip(POPS,[clean,pd,[r for r in pd if r['donor'] in strict],[r for r in pd if r['donor'] in both]]))
    plans={k:reg.au_plan(groups[k],k) for k in POPS[:2]}
    req(plans==load('LOCAL_PAIR_BUDGET_REGISTRY.json'),'MASTER_REGISTRY')
    for k in POPS[2:]:plans[k]=reg.au_subgroup_plans(pd,groups[k],plans['PDAC_58'],k)
    req(plans==load('LOCAL_AU_STRATA_BUDGET_REGISTRY.json'),'SUBGROUP_REGISTRY')
    req({k:reg.au_summarize(groups[k],plans[k]) for k in POPS}==c['au'],'SUPPORT_REPLAY')
    return groups,ids,plans
def matrix(blob,info,required,selected):
    req(len(blob)==info['bytes'] and sha(blob)==info['sha256'],'MATRIX_DIGEST')
    idx={n:i for i,n in enumerate(selected)}
    req(len(idx)==len(selected) and set(idx)<=required,'PROFILE_ORDER')
    x=np.empty((len(idx),info['features']),dtype=np.float64)
    seen=set()
    with gzip.open(io.BytesIO(blob),'rt',encoding='utf8') as f:
        head=f.readline().rstrip('\r\n')
        req(sha(head.encode())==info['header'],'HEADER_DIGEST')
        field,*genes=head.split('\t')
        req(field=='profile_id' and len(genes)==info['features'] and genes==sorted(set(genes)) and all(genes),'GENE_ORDER')
        for line in f:
            pid,*values=line.rstrip('\r\n').split('\t')
            req(pid in required and pid not in seen and len(values)==len(genes),'MATRIX_ROW')
            seen.add(pid)
            try:v=np.asarray(values,dtype=np.float64)
            except ValueError:raise ValueError('NON_NUMERIC') from None
            req(np.isfinite(v).all(),'NONFINITE')
            if pid in idx:x[idx[pid]]=v
    req(seen==required and len(seen)==info['rows'],'MATRIX_SET')
    x.flags.writeable=False
    return tuple(genes),x
def align(panel,genes,x,rgenes,y):
    m={g:j for j,g in enumerate(rgenes)}
    req(set(genes)<=m.keys() and len(m)==len(rgenes),'RNA_COVERAGE')
    req(x.shape==(y.shape[0],len(genes)) and y.shape[1]==len(rgenes),'PANEL_SHAPE')
    yy=np.ascontiguousarray(y[:,[m[g] for g in genes]]);yy.flags.writeable=False
    return dict(panel=panel,genes=genes,array=x,rna=yy)
def panels(paths,c,ids,clean):
    def read(k,st,field):
        info=c['mats'][k];n=info['name']+'.tsv.gz'
        return matrix(fetch(paths,c,n),info,ids[st],[r[field] for r in clean])
    rg,y=read('R00','S005','rna_profile')
    aa=set()
    for k in ('A04','H02'):
        g,x=read(k,'S003','array_profile')
        if k=='A04':aa=set(g)
        else:req(aa<set(g),'PANEL_NESTING')
        yield align(k,g,x,rg,y)
def queue(groups,plans):
    clean=groups[POPS[0]];ix={r['donor']:i for i,r in enumerate(clean)}
    events={i:r['event'] for i,r in enumerate(clean)}
    def indices(names):return [ix[n] for n in names]
    rows=[]
    for pop in POPS:
        universe=set(indices([r['donor'] for r in groups[pop]]))
        for t in plans[pop]:
            rep,f,b=t['rep'],t['fold'],t['budget']
            tr,te=indices(t['train']),indices(t['test']);pool=sorted(universe-set(te))
            inner=[indices(v) for v in t['inner_validation']]
            req(len(te)==len(set(te)) and set(te)<=universe and len(tr)==len(set(tr)) and set(tr)<=set(pool),'OUTER_OVERLAP')
            key=f'{pop}_R{rep:02d}_F{f}_B{b}'
            va={}
            if not t['reasons']:
                req(len(inner)==3 and sorted(sum(inner,[]))==sorted(tr),'INNER_OVERLAP')
                seed=int.from_bytes(hashlib.sha256(json.dumps([681773,'R07_half',key],separators=(',',':')).encode()).digest()[:8],'big')
                va={'ONE_HALF':reg.stratified(tr,events,2,seed)[0],'ONE_THIRD':inner[0]}
                for v in va.values():req(set(v)<set(tr) and len(tr)-len(v)>=6,'GATE_OVERLAP')
            rows.append(dict(key=key,pop=pop,rep=rep,fold=f,budget=b,train=tr,test=te,pool=pool,inner=inner,
                  validation=va,reasons=t['reasons'],all_fold_support=all(not y['reasons'] for y in plans[pop] if y['budget']==b)))
    req(len(rows)==len({r['key'] for r in rows})==1200,'QUEUE_COUNT')
    return rows
def support(rows,clean):
    counts=collections.defaultdict(collections.Counter)
    for r in rows:
        c=counts[r['pop']+'_'+str(r['budget'])];c['planned']+=1
        if r['reasons']:continue
        c['allocated']+=1
        for split,v in r['validation'].items():
            val=[clean[i] for i in v]
            pairs=sum(x['time']<y['time'] for x in val if x['event'] for y in val)
            c[split]+=int(pairs>=10 and sum(x['event'] for x in val)>=2)
    return {k:{n:v[n] for n in ('planned','allocated','ONE_HALF','ONE_THIRD')} for k,v in counts.items()}
def training_panel(panel,idx):
    # Deliberately no validation, test or endpoint argument.
    return tuple(panel[k][idx,:] for k in ('array','rna'))
def active(panel,idx):
    a,b=training_panel(panel,idx)
    return int(np.count_nonzero((a.std(axis=0)>1e-12)&(b.std(axis=0)>1e-12)))
def check_block(panel,z):
    if z['reasons']:return dict(key=z['key'],status='NOT_ALLOCATED')
    tr=z['train'];ix=set(tr)
    parts=[tr]+[sorted(ix-set(v)) for v in z['inner']]+[sorted(ix-set(z['validation'][k])) for k in ('ONE_HALF','ONE_THIRD')]
    out=[active(panel,x) for x in parts]
    return dict(key=z['key'],status='SCREENED',active=out)
def review_zip(out,report):
    p=out/(PREFIX+'_review.zip')
    blob=io.BytesIO()
    with zipfile.ZipFile(blob,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr(zipfile.ZipInfo('SUMMARY.json'),json.dumps(report,sort_keys=True,indent=2,allow_nan=False))
    if p.exists():req(p.read_bytes()==blob.getvalue(),'REVIEW_CHANGED')
    else:atomic(p,blob.getvalue())
    return p
def process(root,out,c,synthetic=False,limit=None):
    paths=inventory(root,c)
    groups,ids,plans=replay(paths,c)
    rows=queue(groups,plans);clean=groups[POPS[0]]
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    req(not out.is_symlink() and not (out.stat().st_mode & 0o077),'PRIVATE_DIRECTORY_REQUIRED')
    state=out/'LOCAL_ONLY';state.mkdir(mode=0o700,exist_ok=True)
    req(not state.is_symlink() and not (state.stat().st_mode&0o077),'PRIVATE_STATE')
    manifest=dict(inputs=digest(c),registry=digest(rows),python=platform.python_version(),numpy=np.__version__,
        code={f:sha((D/f).read_bytes()) for f in ('r11.py','registry.py')},synthetic=synthetic,fit_authorized=False)
    bind=digest(manifest);confirm(state/'MANIFEST.json',manifest)
    confirm(state/'QUEUE.json',rows)
    locked=state/'PREFIT_LOCK.json';files={};summary={};new=0
    for panel in panels(paths,c,ids,clean):
        label=panel['panel'];stats=collections.Counter()
        for j in range(0,len(rows),6):
            group=rows[j:j+6];name=label+'_'+group[0]['key'].rsplit('_B',1)[0]+'.json'
            p=state/name
            if not p.exists():
                req(not locked.exists(),'LOCKED_FILE_LOST')
                if limit is not None and new>=limit:return {'status':'PARTIAL','new':new}
                payload=[check_block(panel,z) for z in group]
                confirm(p,dict(binding=bind,panel=label,results=payload,checksum=digest(payload)))
                new+=1
            req(not p.is_symlink(),'BAD_CHECKPOINT')
            data=p.read_bytes();q=json.loads(data)
            req(q['binding']==bind and q['panel']==label and digest(q['results'])==q['checksum'] and
                [x['key'] for x in q['results']]==[z['key'] for z in group],'CHECKPOINT_CHANGED')
            files[name]=sha(data)
            for z,x in zip(group,q['results']):
                req(x['status']==('NOT_ALLOCATED' if z['reasons'] else 'SCREENED'),'STATUS_CHANGED')
                stats[x['status']]+=1
                if x['status']=='SCREENED':
                    req(len(x['active'])==6 and all(0<=v<=len(panel['genes']) for v in x['active']),'BAD_COUNTS')
                    stats['all_six_at_least_2000']+=int(min(x['active'])>=2000)
                    stats['all_six_positive']+=int(min(x['active'])>0)
        summary[label]=dict(features=len(panel['genes']),**stats)
    req(len(files)==400 and set(summary)=={'A04','H02'},'QUEUE_INCOMPLETE')
    confirm(locked,dict(binding=bind,checkpoints=files))
    report=dict(status='SYNTHETIC_TEST_ONLY' if synthetic else 'PREFIT_COMPLETE_HOLD_ENDPOINT_MATERIAL_AND_FITS',
        clinical_fit_authorized=False,trained_models=0,person_level_export=False,profiles=736,molecular_pairs=71,
        clean_pairs=len(clean),planned_per_panel=len(rows),checkpoints=len(files),panels=summary,
        allocation_and_gate_geometry=support(rows,clean),code=manifest['code'],python=manifest['python'],numpy=manifest['numpy'])
    p=review_zip(out,report)
    return dict(status=report['status'],new=new,review=str(p),lock=sha(locked.read_bytes()))
def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.home())
    ap.add_argument('--out',type=Path,default=Path.home()/'P6_ICGC_R11_PREFIT_RUNS'/'R11_01')
    ap.add_argument('--inventory',action='store_true')
    args=ap.parse_args()
    try:
        c=spec()
        if args.inventory:
            print('VERIFIED_FILES',len(inventory(args.root,c)));return
        ans=process(args.root,args.out,c)
        print(ans['status'],'NEW_CHECKPOINTS',ans['new'])
        print('LOCAL_PREFIT_SHA256',ans['lock'])
        print('REVIEW_ZIP',ans['review'])
    except Exception as ex:
        msg=str(ex)
        if not (re.fullmatch('[A-Z0-9_]{2,64}',msg) or all(re.fullmatch('(MISSING|HASH_MISMATCH) [A-Za-z0-9_.]+',x) for x in msg.splitlines())):msg='LOCAL_INPUT_OR_STATE_ERROR'
        print('HOLD',type(ex).__name__,msg);sys.exit(2)
if __name__=='__main__':main()
