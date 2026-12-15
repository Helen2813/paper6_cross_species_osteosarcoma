#!/usr/bin/env python3
"""Read-only checkpoint and source integrity audit; standard library only.
No model imports, training, outcome evaluation, R, vendor execution or networking.
"""
from __future__ import annotations
import argparse, collections, csv, fcntl, hashlib, json, os, pathlib, re, sys, tempfile, time, zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
import P6_06C_SIM_SECURITY_CONSTANTS_r01 as C
P=pathlib.Path; HOME=P.home(); HERE=P(__file__).resolve().parent
ROOT=HOME/'P6_NEW_BENCHMARK_RUNS'
RUN=ROOT/'P6_06C_SIM_SCIENTIFIC_20261211T163803Z__3rr2qjq'
REPO=HOME/'Documents/paper6_cross_species_osteosarcoma'
BUNDLE='rework/P6_06C_SIM_EXECUTION_CANDIDATE_r02'
RECOVERY='COXTL_CV_WRITE_RECOVERY_R02'
PREFIX='P6_06C_SIM_SECURITY_PARTIAL_AUDIT_R01'
NOTE='P6_PROTOCOL_06C_SIM_SECURITY_PARTIAL_COVERAGE_AMENDMENT_r01.md'
GROUPS={'python':('M0_HIST_B0','M0_TUNED_RIDGE','M1_POS','M1_NEG','M1_TRAIN_SIGN','M1_SIGN_FIXED05','M1_SIGN_CONF','M2_HIST_A1','M3_TARGET_PLUS_SCORE','M3_TARGET_PLUS_SCORE_PENALIZED','M0_EXPANDED_RIDGE','M4_UTILITY_GATE'), 'rtl':('COXTL_NAIVE','COXRTL_AUTHOR_IND','COXRTL_AUTHOR_TRANS','COXRTL_CERTIFIED_IND','COXRTL_CERTIFIED_TRANS'),'lgd':('COXTL_LGD',),'potl':('POTL',)}
OK={'VALID_TECHNICAL_FIT','RETURNED_UNCERTIFIED_DENSITY'}
ALL_STATUS=OK|{'HOLD','UNAVAILABLE'}
BLOCKED='SIM06_015_171'; BLOCKED_ATTEMPTS=('attempt_449_mh_v','attempt_e862a2zc','attempt_j18oj51w')

def need(x,msg):
    if not x: raise RuntimeError(msg)
def filehash(p):
    h=hashlib.sha256()
    with P(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(P(p).read_text())
def utc():return datetime.now(timezone.utc).isoformat()
def rowid(r):return r['cell']+'_'+str(int(r['replicate'])).zfill(3)
def atomic_json(p,d):
    p=P(p);fd,n=tempfile.mkstemp(prefix='.pending_',dir=p.parent)
    try:
        with os.fdopen(fd,'w') as f:json.dump(d,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
        os.link(n,p)
    finally:P(n).unlink(missing_ok=True)
@contextmanager
def locked(run,write=False):
    # Do not create/delete the existing lock file; fail if it is held.
    with (run/'.execution.lock').open('r+' if write else 'r') as f:
        fcntl.flock(f,(fcntl.LOCK_EX if write else fcntl.LOCK_SH)|fcntl.LOCK_NB)
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)

def ensure_safe_path(root,rel):
    p=P(rel);need(not p.is_absolute() and '..' not in p.parts,'invalid relative path');q=(root/p).resolve()
    need(q.is_relative_to(root.resolve()),'path outside root');return q

def no_evaluation(run):
    for n in ('PREDICTION_LOCK.json','evaluation','EVALUATION_STARTED.json','PARTIAL_PREDICTION_LOCK.json'):
        need(not (run/n).exists(),'evaluation/lock already present: '+n)
    need(not list(run.glob('P6_06C_SIM_SCIENTIFIC_EVAL_*')),'evaluation output exists')

def frozen_files(repo,run):
    need(run.name==RUN.name,'unexpected run directory');need(filehash(run/'FREEZE.json')==C.FREEZE_SHA,'freeze mismatch')
    need((run/'FREEZE.sha256').read_text().strip()==C.FREEZE_SHA,'freeze receipt mismatch');f=read(run/'FREEZE.json')
    need(f['status']=='APPROVED_06C_LOCAL_FREEZE' and f['approval']=='APPROVE_06C_5000_ALL_METHODS_R02' and not f['scientific_metrics_computed'],'freeze status')
    need(f['bundle']==C.BUNDLE_FILES,'bundle identity');need(filehash(repo/BUNDLE/'SHA256SUMS.txt')==C.MAN_SHA,'bundle manifest mismatch')
    expected={BUNDLE+'/'+n:h for n,h in C.BUNDLE_FILES.items()};expected[BUNDLE+'/SHA256SUMS.txt']=C.MAN_SHA
    expected.update({'rework/'+n:h for n,h in C.OLD_DEPS.items()})
    need(f['files']==expected,'frozen file manifest mismatch')
    for n,h in expected.items():need(filehash(ensure_safe_path(repo,n))==h,'source changed: '+n)
    need(filehash(run/'SEED_REGISTRY.tsv')==f['registry_sha256']==C.REG_SHA,'registry mismatch')
    need(filehash(run/'BOOTSTRAP_PLAN.json')==f['bootstrap_sha256']==C.BOOT_SHA,'bootstrap mismatch')
    with (run/'SEED_REGISTRY.tsv').open(newline='') as h:rr=list(csv.DictReader(h,delimiter='\t'))
    need(len(rr)==len({rowid(r) for r in rr})==5000,'registry count')
    need(collections.Counter(r['origin'] for r in rr)=={'LOCKED_06B':4500,'NEW_R0_ROOT':500},'registry origins')
    need([rowid(r) for r in rr]==[f'SIM06_{i:03d}_{j:03d}' for i in range(20) for j in range(250)],'registry order')
    old=P(f['old_run']);need(filehash(old/'FREEZE.json')==f['old_freeze_sha256']==C.OLD_FREEZE_SHA,'old freeze mismatch')
    need(filehash(old/'PREDICTION_LOCK.json')==f['old_lock_sha256']==C.OLD_LOCK_SHA,'old lock mismatch')
    reg=run/RECOVERY;need(filehash(reg/'RECOVERY.json')==C.REC_SHA and filehash(reg/'LEGACY_VERIFICATION.json')==C.CERT_SHA,'CoxTL recovery identity')
    for n,h in C.RECOVERY_FILES.items():need(filehash(reg/n)==h,'CoxTL recovery file changed: '+n)
    cert=read(reg/'LEGACY_VERIFICATION.json');need(len(cert['certificates'])==465,'legacy certificates count')
    for rid,h in cert['certificates'].items():need(filehash(reg/'legacy_replay'/rid/'CERTIFICATE.json')==h,'legacy certificate changed '+rid)
    return f,rr

def locate_archive(root,name,digest):
    for p in sorted(root.rglob(name))+[HOME/'Downloads'/name]:
        if p.is_file() and filehash(p)==digest:return p
    raise RuntimeError('exact prior review archive missing: '+name)

def old_snapshot(run):
    p=locate_archive(run.parent,C.PRIOR_AUDIT_NAME,C.PRIOR_AUDIT_SHA)
    with zipfile.ZipFile(p) as z:
        need(z.testzip() is None,'prior audit CRC')
        a=json.loads(z.read('CHECKPOINT_HASHES.json'))
    need(len(a)==5537,'prior snapshot count');return a

def verify_receipt(run,r,g):
    rid=rowid(r);p=run/'draws'/rid/g;q=read(p/'RECEIPT.json')
    need(q['row']==r and q['group']==g and q['stage']=='SCIENTIFIC_FIT','receipt identity '+rid+'/'+g)
    need(set(q['methods'])==set(GROUPS[g]) and all(v['status'] in ALL_STATUS for v in q['methods'].values()),'method ledger '+rid+'/'+g)
    need(filehash(p/'PREDICTIONS.npz')==q['prediction_sha256'],'prediction hash '+rid+'/'+g)
    # Verify NPZ member names and CRC, without loading arrays, scores or outcomes into a numeric runtime.
    with zipfile.ZipFile(p/'PREDICTIONS.npz') as z:
        need(z.testzip() is None and len(set(z.namelist()))==len(z.namelist()),'prediction archive '+rid+'/'+g)
        need(set(z.namelist())=={k+'.npy' for k,v in q['methods'].items() if v['status'] in OK},'status/member mismatch '+rid+'/'+g)
    if g=='python':need(filehash(p/'OUTCOMES.npz')==q['outcomes_sha256'],'outcome hash '+rid)
    else:need(q['outcomes_sha256'] is None and not (p/'OUTCOMES.npz').exists(),'unexpected outcome '+rid+'/'+g)
    meta=q['metadata'];need(re.fullmatch(r'[0-9a-f]{64}',meta['generator_digest']) is not None,'generator digest '+rid)
    attempt=ensure_safe_path(run,meta['attempt']);need(attempt.parent==(run/'attempts'/rid/g).resolve(),'attempt location '+rid+'/'+g)
    a=read(attempt/'START.json');need(a['row']==r and a['group']==g,'attempt identity '+rid+'/'+g)
    need(read(attempt/'FINISH.json')['status']=='COMMITTED','attempt not committed '+rid+'/'+g)
    if g!='python':need(filehash(attempt/'output/R_REPORT.json')==meta['adapter_report_sha256'],'raw R report hash '+rid+'/'+g)
    if g=='lgd' and q['methods']['COXTL_LGD']['status']=='VALID_TECHNICAL_FIT':
        raw=read(attempt/'output/R_REPORT.json');need(raw['status']=='VALID_TECHNICAL_FIT' and raw.get('cv_fit_count')==75,'CoxTL legacy fit count')
        if 'cv_writes' in raw:
            w=raw['cv_writes'];fs=raw['cv_observed_fits'];idx=raw['cv']['selected_index'];full=[(j,k) for j in range(1,16) for k in range(1,6)]
            need([(x['j'],x['k']) for x in w]==full and [(x['j'],x['k']) for x in fs]==full and all(x['finite'] is True for x in w+fs if x['j']==idx),'CoxTL CV writes '+rid)
        else:
            cp=run/RECOVERY/'legacy_replay'/rid/'CERTIFICATE.json';cert=read(cp)
            need(cert['original_receipt_sha256']==filehash(p/'RECEIPT.json') and cert['original_prediction_sha256']==q['prediction_sha256'] and cert['equal_prediction'] is True and cert['written_cells']==75,'CoxTL legacy certification '+rid)
    return {'receipt_sha256':filehash(p/'RECEIPT.json'),'prediction_sha256':q['prediction_sha256'],'outcomes_sha256':q['outcomes_sha256']},meta['generator_digest'],{k:v['status'] for k,v in q['methods'].items()}

def coverage(run,rr):
    hashes={};counts=collections.Counter();per=collections.defaultdict(collections.Counter);statuses=collections.defaultdict(collections.Counter)
    for i,r in enumerate(rr):
        rid=rowid(r);dig=set()
        for g in GROUPS:
            if not (run/'draws'/rid/g).exists():continue
            h,d,s=verify_receipt(run,r,g);hashes[rid+'/'+g]=h;dig.add(d);counts[g]+=1;per[r['cell']][g]+=1
            for k,v in s.items():statuses[k][v]+=1
        need(len(dig)<=1,'group data mismatch '+rid)
        if (i+1)%1000==0:print('AUDITED_REGISTRY_ROWS:',i+1,'/',len(rr),flush=True)
    prior=old_snapshot(run);need(all(hashes.get(k)==v for k,v in prior.items()),'previous checkpoint changed')
    rtl={k.split('/')[0] for k in hashes if k.endswith('/rtl')};need(rtl=={rowid(r) for r in rr[:3921]},'RTL coverage differs from security pause; investigate')
    blocked=[]
    for n in BLOCKED_ATTEMPTS:
        a=run/'attempts'/BLOCKED/'rtl'/n;start=read(a/'START.json');need(start['row']==rr[3921] and start['group']=='rtl' and not (a/'FINISH.json').exists(),'blocked attempt changed')
        files={str(p.relative_to(a)):{'sha256':filehash(p),'bytes':p.stat().st_size} for p in sorted(a.rglob('*')) if p.is_file()}
        blocked.append({'attempt':n,'utc':start['utc'],'files':files})
    tab=[dict(cell=r['cell'],regime=r['regime'],events=int(r['events']),planned=250,**{g:per[r['cell']][g] for g in GROUPS}) for r in rr if int(r['replicate'])==0]
    return hashes,dict(counts),tab,dict(statuses),blocked

def package(run,f,hashes,counts,tab,statuses,blocked):
    out=P(tempfile.mkdtemp(prefix=PREFIX+'_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'_',dir=run.parent))
    data={'status':'PASS_READONLY_PARTIAL_COVERAGE_AUDIT_NO_METRICS','freeze_sha256':C.FREEZE_SHA,'registry_sha256':C.REG_SHA,'utc':utc(),'counts':{g:counts.get(g,0) for g in GROUPS},'n_planned':5000,'rtl_unattempted_or_interrupted':5000-counts.get('rtl',0),'full_rtl_cells':sum(r['rtl']==250 for r in tab),'partial_rtl_cells':sum(0<r['rtl']<250 for r in tab),'empty_rtl_cells':sum(r['rtl']==0 for r in tab),'scientific_metrics_computed':False,'models_executed':False,'security_status':'HOLD_RTL_AND_SHARED_R_RUNTIME','source_integrity_only_not_security_certification':True}
    for n,v in [('SUMMARY.json',data),('CHECKPOINT_HASHES.json',hashes),('METHOD_STATUS_COUNTS.json',statuses),('BLOCKED_ATTEMPTS.json',blocked)]:atomic_json(out/n,v)
    with (out/'COVERAGE.tsv').open('x',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(tab[0]),delimiter='\t');w.writeheader();w.writerows(tab)
    note=HERE/NOTE; (out/NOTE).write_bytes(note.read_bytes())
    files=sorted(out.iterdir());(out/'SHA256SUMS.txt').write_text(''.join(filehash(x)+'  '+x.name+'\n' for x in files))
    z=out/(out.name+'_review.zip')
    with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as fz:
        for p in files+[out/'SHA256SUMS.txt']:fz.write(p,p.name)
    print(json.dumps(data,indent=2));print('REVIEW_ZIP:',z,flush=True)
    return z

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--repo',type=P,default=REPO);ap.add_argument('--run',type=P,default=RUN);a=ap.parse_args()
    with locked(a.run):
        no_evaluation(a.run);f,rr=frozen_files(a.repo,a.run);package(a.run,f,*coverage(a.run,rr))
    return 0
if __name__=='__main__':raise SystemExit(main())
