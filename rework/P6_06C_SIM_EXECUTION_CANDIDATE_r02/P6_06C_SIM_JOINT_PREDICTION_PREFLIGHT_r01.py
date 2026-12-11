#!/usr/bin/env python3
"""Joint prediction interface; TECHNICAL ONLY. No scientific draws or performance.
Reuses verified modules, writes per-case receipts, never refits the frozen 06B run.
The proposed 5000-row registry is metadata; a scientific runner/freeze is separate.
"""
from __future__ import annotations
import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
sys.dont_write_bytecode=True
import argparse,csv,hashlib,io,json,pathlib,shutil,subprocess,tempfile,time,traceback,zipfile
from datetime import datetime,timezone
from collections import Counter
import numpy as np
import P6_06C_SIM_COMPARATOR_SMOKE_r01 as support
import P6_06C_SIM_COXRTL_FULL_ADAPTER_r01 as rtl
import P6_06C_SIM_COXRTL_DENSITY_CERTIFICATE_r02 as cert
import P6_06C_SIM_COMPARATOR_ADAPTER_PREFLIGHT_r03 as prior_adapter
import P6_06C_SIM_UTILITY_TECH_r01 as utility
P=pathlib.Path; HERE=P(__file__).resolve().parent; HOME=P.home(); ROOT=HOME/'P6_NEW_BENCHMARK_RUNS'
PREFIX='P6_06C_SIM_JOINT_PREDICTION_PREFLIGHT_R01'
PREVIOUS={
 'rtl':('P6_06C_SIM_COXRTL_FULL_ADAPTER_TECH_R01_20261210T211035Z_lmdd8lt3_review.zip','3ef8d18fd32e0339f9c329fb2d716ffe13f7c5c8f5d1197ec6caab1f08d99b6b'),
 'other':('P6_06C_SIM_COMPARATOR_ADAPTER_PREFLIGHT_R03_20261210T195516Z_s5aupm8h_review.zip','1ae9ec2e3c8e4303c91b6de58c018613d98c8a90d17e0fd80f3808358b520855'),
 'utility':('P6_06C_SIM_UTILITY_TECH_20261210T182849Z_l9d9xox6_review.zip','7a8edf47f94615f64aa772231584271dcb80bd9383dcfb8731ed8517c1c0ff5b')}
OLD_RUN=ROOT/'P6_06B_SIM_SCIENTIFIC_20261209T215557Z_eihens7s'
RECOVERY_SHA='73a4e75f12e31bf60b285ce73db626a3267f47cd3bec1c59353de5e9ec6ac097'
BRIDGE=HERE/'P6_06C_SIM_COXTL_POTL_PREDICTION_BRIDGE_r01.R'
OLD_METHODS=('M0_HIST_B0','M0_TUNED_RIDGE','M1_POS','M1_NEG','M1_TRAIN_SIGN','M1_SIGN_FIXED05','M1_SIGN_CONF','M2_HIST_A1')
NEW_METHODS=('M3_TARGET_PLUS_SCORE','M3_TARGET_PLUS_SCORE_PENALIZED','M0_EXPANDED_RIDGE','M4_UTILITY_GATE')
RTL_MAP={'NAIVE':'COXTL_NAIVE','AUTHOR_IND':'COXRTL_AUTHOR_IND','AUTHOR_TRANS':'COXRTL_AUTHOR_TRANS','CERTIFIED_IND':'COXRTL_CERTIFIED_IND','CERTIFIED_TRANS':'COXRTL_CERTIFIED_TRANS'}
METHODS=OLD_METHODS+NEW_METHODS+tuple(RTL_MAP.values())+('COXTL_LGD','POTL')
CELLS=(1,5,19) # R2/10, R2/29, R0/150: known failure, primary, high-budget success
N_PROPOSED=250
need=support.require
sha=support.sha

def filehash(p):return sha(P(p).read_bytes())

def check_manifest(base):
    lines=(base/'SHA256SUMS.txt').read_text().splitlines(); seen=set()
    for line in lines:
        h,n=line.split('  ',1); q=base/n
        need(P(n).name==n and n not in seen and q.is_file() and filehash(q)==h,'bundle manifest '+n);seen.add(n)
    need(P(__file__).name in seen and BRIDGE.name in seen,'bundle manifest incomplete')
    return len(seen)

def open_checked(p,h):
    need(filehash(p)==h,'archive hash '+str(p));z=zipfile.ZipFile(p);need(z.testzip() is None,'archive CRC')
    if 'SHA256SUMS.txt' in z.namelist():
        entries=[line.split('  ',1) for line in z.read('SHA256SUMS.txt').decode().splitlines()]
        need(len(entries)==len(set(n for _,n in entries)) and len(z.namelist())==len(set(z.namelist())),'duplicate manifest')
        need(set(n for _,n in entries)==set(z.namelist())-{'SHA256SUMS.txt'},'manifest coverage')
        need(all(sha(z.read(n))==h for h,n in entries),'archive SHA256 manifest')
    return z

def locate(name,h,archive_dir=None):
    candidates=([archive_dir/name] if archive_dir else [])+sorted(ROOT.rglob(name))+[HOME/'Downloads'/name]
    for p in candidates:
        if p.is_file() and filehash(p)==h:return p
    raise RuntimeError('Verified archive not found: '+name)

def prior_reports(archive_dir):
    result={}
    for k,(name,h) in PREVIOUS.items():
        path=locate(name,h,archive_dir)
        with open_checked(path,h) as z:
            r=json.loads(z.read('REPORT.json'));need(r['scientific_seeds_used']==0,'previous scientific usage')
            if k=='rtl':
                need(r['status']=='PASS_COXRTL_FULL_ADAPTER_TECH_ONLY_HOLD_SCIENTIFIC_FITS' and len(r['rows'])==20,'RTL preflight status')
                pred={i:{x:a.copy() for x,a in np.load(io.BytesIO(z.read(f'technical_cell{i:02d}_predictions.npz')),allow_pickle=False).items()} for i in CELLS}; result['rtl_predictions']=pred
            elif k=='other':need(r['status']=='PREFLIGHT_COMPLETE_REVIEW_REQUIRED_HOLD_SCIENTIFIC_FITS' and len(r['rows'])==60,'other preflight status')
            else:need(r['status']=='PASS_06C_SIM_UTILITY_TECH_ONLY_HOLD_COMPARATORS_AND_FREEZE' and len(r['cells'])==20,'utility preflight status')
            result[k]=r
    return result

def historical(args,tmp):
    deps=args.deps or args.repo/'rework'
    for n,h in utility.DEPS.items():need(filehash(deps/n)==h,'06B dependency hash '+n)
    grid=support.load(deps/'P6_06B_SIM_INTEGRATED_TECH_r01.py','joint_grid')
    old=support.load(deps/'P6_06B_SIM_EXECUTION_CANDIDATE_r01.py','joint_old')
    tech=support.load(deps/'P6_06B_SIM_TECH_PREFLIGHT_r01.py','joint_tech')
    utility.OLD_RIDGE=grid.Breslow
    grid.GRID=grid.GRID+((80,'R0',False),(150,'R0',False))
    mods=[]; folder=tmp/'scripts';folder.mkdir()
    for j,(name,h) in enumerate(tech.SOURCES.items()):
        data=(args.source_export/'scripts'/name).read_bytes() if args.source_export else support.git(args.repo,'show',support.BASE+':scripts/'+name)
        need(sha(data)==h,'historical source '+name);f=folder/name;f.write_bytes(data);mods.append(support.load(f,'joint_hist'+str(j)))
    return grid,old,tech,*mods

def registry(old,grid,args,out):
    # On Mac verify the entire old prediction lock, not only a digest of the lock JSON.
    if args.local_self_test:
        need(args.recovery_archive is not None and filehash(args.recovery_archive)==RECOVERY_SHA,'recovery archive required for local test')
        with zipfile.ZipFile(args.recovery_archive) as z:
            raw=z.read('CANDIDATE_SEED_REGISTRY.tsv')
            need(sha(raw)==old.REG_SHA and sha(z.read('CANDIDATE_BOOTSTRAP_REGISTRY.tsv'))==old.BOOT_SHA,'old registry digest')
            need(sha(z.read('FREEZE.json'))==utility.FREEZE_SHA and sha(z.read('PREDICTION_LOCK.json'))==utility.LOCK_SHA,'old lock metadata')
        rr=list(csv.DictReader(io.StringIO(raw.decode()),delimiter='\t'));lock_status='METADATA_ONLY_LOCAL_NO_ORIGINAL_ARRAYS'
    else:
        need(filehash(args.run/'FREEZE.json')==utility.FREEZE_SHA and filehash(args.run/'PREDICTION_LOCK.json')==utility.LOCK_SHA,'old lock digest')
        rr=old.validate_registry(args.run);old.verify_lock(args.run,rr);lock_status='ALL_9000_RECEIPTS_AND_ARRAY_HASHES_VERIFIED'
    need(len(rr)==9000 and len({old.rowid(r) for r in rr})==9000,'old registry length/ids')
    keys=list(rr[0]);old_seeds={int(r[k]) for r in rr for k in keys[4:] if r[k]}
    existing=[];new=[];new_explicit=[];extra=[]
    for i,(events,reg,null) in enumerate(grid.GRID):
        group=sorted([r for r in rr if r['cell']==f'SIM06_{i:03d}'],key=lambda r:int(r['replicate']))
        need(len(group)==(500 if i<18 else 0),'old grid membership')
        for j in range(N_PROPOSED):
            flat=i*N_PROPOSED+j
            if i<18:
                r=dict(group[j]);need(int(r['replicate'])==j and int(r['events'])==events and r['regime']==('NULL_SOURCE_R2' if null else reg),'paired row mismatch');r['origin']='LOCKED_06B';existing.append(r)
            else:
                n=(i-18)*N_PROPOSED+j;ms=1710000000+1000*n;ss=1720000000+100*n
                r=dict(cell=f'SIM06_{i:03d}',events=str(events),regime=reg,replicate=str(j),data_root=str(1700000000+n),target_model_seed=str(ms+20),source_model_seed=str(ms+100),split_seed=str(ss+1),permutation_seed=str(ss+2),null_source_seed='',origin='NEW_R0_ROOT');new.append(r)
                new_explicit.extend(int(r[k]) for k in keys[4:] if r[k])
            r.update(gate_seed=str(1740000000+10*flat),coxrtl_seed=str(1730000000+10*flat),coxtl_seed=str(1730000000+10*flat+1),potl_seed=str(1730000000+10*flat+2))
            extra.extend([int(r[k]) for k in ('coxrtl_seed','coxtl_seed','potl_seed')]+[int(r['gate_seed'])+k for k in range(4)])
    planned=existing+new;added=new_explicit+extra
    need(len(existing)==4500 and len(new)==500 and len(planned)==5000,'proposal size')
    need(len(added)==len(set(added)) and not set(added)&old_seeds,'new explicit seed collision with old registry')
    # Known technical ranges; all new seeds lie in separate bands. Historical namespaces
    # reconstructed previously end below these ranges. Do not claim global RNG independence.
    need(min(added)>=1700000000 and max(added)<1800000000,'new seed range')
    need(len({r['data_root'] for r in planned})==5000,'root collision')
    with (out/'PROPOSED_SEED_REGISTRY.tsv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys+['origin','gate_seed','coxrtl_seed','coxtl_seed','potl_seed'],delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(planned)
    return {'status':'PROPOSED_NOT_FROZEN_NO_RNG_INSTANTIATED','old_lock':lock_status,'old_rows':4500,'new_rows':500,'rows':5000,'new_explicit_and_gate_child_seed_count':len(added),'old_explicit_seed_count':len(old_seeds),'known_old_explicit_collisions':0,'seed_registry_sha256':filehash(out/'PROPOSED_SEED_REGISTRY.tsv'),'limitation':'Intentional reuse of 4500 data roots and their old baseline seeds. No global historical RNG audit or bootstrap registry yet. Scientific roots not instantiated.'}

def gate_record(x,t,y,src,seed):
    # Same mathematical policy as utility.gate; retain action, evidence, reasons.
    f=utility.folds(y,seed,3);diff=[];nf=0
    try:
        for k in range(3):
            tr=f!=k;g=utility.folds(y[tr],seed+1+k,2 if y.sum()==10 else 3)
            m0=utility.tune(x[tr],t[tr],y[tr],g);m3=utility.tune(x[tr],t[tr],y[tr],g,src,False)
            nf+=m0['fits']+m3['fits'];diff.append(utility.validate(x,t,y,tr,m3,src)-utility.validate(x,t,y,tr,m0,None))
        val=float(sum(diff)/y.sum());need(np.isfinite(val),'invalid gate evidence')
        return {'action':utility.choose(val),'fits':nf,'reason':'VALID_EVIDENCE','evidence_nats_per_event':val,'decision_fold':f.tolist()}
    except Exception as e:
        if not utility.recoverable(e):raise
        return {'action':'M0','fits':nf,'reason':'INVALID_EVIDENCE:'+str(e),'evidence_nats_per_event':None,'decision_fold':f.tolist()}

def python_models(grid,old,tech,c,d,torch,i):
    ms=1511000000+1000*i;ss=1521000000+100*i;gs=1531000000+100*i
    tr=tech.training_only(d);x,t,y=tr.X_target_train,tr.target_train_time,tr.target_train_event
    state,diag=old.train_components(grid,tech,c,tr,ms,ss+1,ss+2,torch)
    pred,fail=old.predict_components(c,state,diag,d['X_target_test'],torch)
    rec={k:{'status':'VALID_TECHNICAL_FIT'} if k in pred else {'status':'UNAVAILABLE','reason':fail[k]} for k in OLD_METHODS}
    need('model' in state and 'ridge' in state,'technical source or reference unavailable');model=state['model'];before=old.state_hash(model);mp=state['mp']
    def src(train,other):
        with torch.no_grad():
            a=torch.as_tensor(train,dtype=torch.float32).unsqueeze(0);aa=torch.as_tensor(other,dtype=torch.float32).unsqueeze(0)
            z,zo,_,_=c.standardize_train_test(a,aa);s=model(c.align_target_to_source(z,mp)).numpy()[0].copy();so=model(c.align_target_to_source(zo,mp)).numpy()[0].copy() if len(other) else np.empty(0,dtype=np.float32);return s,so
    s,so=src(x,d['X_target_test']);need(np.array_equal(s,state['risk_train']) and np.array_equal(so,pred['M1_POS']),'old source score identity')
    f=utility.folds(y,ss+1,3);need(np.array_equal(f,state['ridge']['fold']),'old fold identity')
    for name,sc,pen,lams in [('M3_TARGET_PLUS_SCORE',src,False,utility.LAM),('M3_TARGET_PLUS_SCORE_PENALIZED',src,True,utility.LAM),('M0_EXPANDED_RIDGE',None,True,utility.EXT)]:
        start=time.monotonic()
        try:
            q=utility.tune(x,t,y,f,sc,pen,lams);_,z=utility.design(x,d['X_target_test'],sc);p=z@q['beta'];need(p.shape==(500,) and np.isfinite(p).all(),'nonfinite prediction')
            pred[name]=p;rec[name]={'status':'VALID_TECHNICAL_FIT','seconds':time.monotonic()-start,'lambda':q['lambda'],'cv_scores':q['scores'].tolist(),'fit_count':q['fits'],'max_grad':q['max_grad']}
        except Exception as ex:
            if not utility.recoverable(ex):raise
            rec[name]={'status':'UNAVAILABLE','seconds':time.monotonic()-start,'reason':str(ex)}
    start=time.monotonic();g=gate_record(x,t,y,src,gs)
    # Recheck with the previous validated implementation in technical mode only.
    need(utility.gate(x,t,y,src,gs)==(g['action'],g['fits'],g['reason']),'gate implementation mismatch')
    chosen='M0_TUNED_RIDGE' if g['action']=='M0' else 'M3_TARGET_PLUS_SCORE';g['chosen']=chosen;g['seconds']=time.monotonic()-start
    if chosen in pred:pred['M4_UTILITY_GATE']=pred[chosen].copy();g['status']='VALID_TECHNICAL_FIT'
    else:g['status']='UNAVAILABLE';g['reason']+='; FINAL_SELECTED_MODEL_UNAVAILABLE'
    rec['M4_UTILITY_GATE']=g
    need(old.state_hash(model)==before,'source mutated');need(set(rec)==set(OLD_METHODS+NEW_METHODS),'Python method accounting')
    return pred,rec,{'old_diagnostics':diag,'generator_digest':old.hash_arrays(d),'source_digest':before}

def validate_arrays(pred,rec,expected):
    need(set(rec)==set(expected) and set(pred)<=set(expected),'method ledger incomplete')
    for k,v in rec.items():
        accepted=v['status'] in ('VALID_TECHNICAL_FIT','RETURNED_UNCERTIFIED_DENSITY')
        need((k in pred)==accepted,'status/prediction mismatch '+k)
        if accepted:need(np.asarray(pred[k]).shape==(500,) and np.isfinite(pred[k]).all(),'invalid array '+k)

def bridge_read(folder,method,i,seed,expected,ev):
    rr=json.loads((folder/'R_REPORT.json').read_text())
    need(rr['cell']==i and rr['method']==method and rr['seed']==seed and rr['technical_only'] is True and not rr['heldout_outcomes_used'],'bridge report identity')
    need(rr['status']==expected['status'],'prior preflight status changed: '+method)
    if method=='CoxTL_LGD':need(rr.get('cv')==expected.get('cv'),'prior CoxTL CV changed')
    else:need(rr.get('valid_candidates')==expected.get('valid_candidates') and rr.get('selected_xi')==expected.get('selected_xi'),'prior POTL tuning changed')
    if rr['status']=='VALID_TECHNICAL_FIT':
        b=cert.binary_read(folder/'beta.bin',(50,));p=cert.binary_read(folder/'score.bin',(500,));need(np.allclose(p,ev@b,atol=1e-9,rtol=1e-9),'prediction coefficient projection mismatch')
        rr['beta_sha256']=filehash(folder/'beta.bin');rr['score_sha256']=filehash(folder/'score.bin');return rr,p
    need(not (folder/'beta.bin').exists() and not (folder/'score.bin').exists(),'failed fit exported score')
    return rr,None

def write_draw(old,folder,pred,rec,extra,methods):
    validate_arrays(pred,rec,methods);folder.mkdir()
    p=folder/'PREDICTIONS.npz';need(not p.exists(),'existing prediction file')
    with p.open('xb') as f:np.savez_compressed(f,**pred)
    receipt={'methods':rec,'metadata':extra,'prediction_sha256':filehash(p),'technical_only':True}
    old.dump(folder/'RECEIPT.json',receipt);return verify_draw(folder,methods)

def verify_draw(folder,methods):
    receipt=json.loads((folder/'RECEIPT.json').read_text());p=folder/'PREDICTIONS.npz';need(filehash(p)==receipt['prediction_sha256'],'prediction digest mismatch')
    with np.load(p,allow_pickle=False) as z:validate_arrays({k:z[k] for k in z.files},receipt['methods'],methods)
    return {'receipt_sha256':filehash(folder/'RECEIPT.json'),'prediction_sha256':filehash(p)}

def fixtures(old,tmp):
    n=0;rec={'valid':{'status':'VALID_TECHNICAL_FIT'},'failed':{'status':'HOLD'},'uncertified':{'status':'RETURNED_UNCERTIFIED_DENSITY'}};pred={'valid':np.arange(500.),'uncertified':np.arange(500.)}
    folder=tmp/'fixture';write_draw(old,folder,pred,rec,{},tuple(rec));n+=1
    try:validate_arrays(dict(pred,failed=np.arange(500.)),rec,tuple(rec))
    except RuntimeError:n+=1
    else:raise RuntimeError('failed-fit score accepted')
    p=folder/'PREDICTIONS.npz';p.write_bytes(p.read_bytes()+b'changed')
    try:verify_draw(folder,tuple(rec))
    except RuntimeError:n+=1
    else:raise RuntimeError('tampering not detected')
    # R binary bridge test, including rejected prediction output.
    f=tmp/'bridge_fixture';f.mkdir();x=np.arange(25000.).reshape(500,50)/25000;b=np.arange(50.)/50
    r={'cell':19,'method':'POTL_FULL','seed':123,'technical_only':True,'heldout_outcomes_used':False,'status':'VALID_TECHNICAL_FIT','valid_candidates':1,'selected_xi':1}
    support.write(f/'R_REPORT.json',r);cert.binary_write(f/'beta.bin',b);cert.binary_write(f/'score.bin',x@b);_,p=bridge_read(f,'POTL_FULL',19,123,r,x);need(np.array_equal(p,x@b),'bridge fixture');n+=1
    r['status']='HOLD';support.write(f/'R_REPORT.json',r)
    try:bridge_read(f,'POTL_FULL',19,123,r,x)
    except RuntimeError:n+=1
    else:raise RuntimeError('bridge failure left arrays accepted')
    (f/'score.bin').unlink();(f/'beta.bin').unlink();_,p=bridge_read(f,'POTL_FULL',19,123,r,x);need(p is None,'bridge absence');n+=1
    return n

def r_run(command,env,log,timeout):
    with log.open('xb') as h:
        p=subprocess.run(command,env=env,stdout=h,stderr=subprocess.STDOUT,timeout=timeout)
    need(p.returncode==0,'R process failed; see '+log.name)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--repo',type=P,default=HOME/'Documents/paper6_cross_species_osteosarcoma');ap.add_argument('--run',type=P,default=OLD_RUN);ap.add_argument('--intake',type=P);ap.add_argument('--archive-dir',type=P);ap.add_argument('--out-root',type=P,default=ROOT);ap.add_argument('--local-self-test',action='store_true');ap.add_argument('--source-export',type=P);ap.add_argument('--deps',type=P);ap.add_argument('--recovery-archive',type=P);args=ap.parse_args()
    need(args.local_self_test or (args.source_export is None and args.deps is None and args.recovery_archive is None),'alternate inputs only for local tests')
    manifest_count=check_manifest(HERE);rtl.check_dependencies();prior_adapter.support() # check historical r03 files
    if not args.local_self_test:
        need(shutil.which('Rscript') is not None,'Rscript unavailable');need(support.git(args.repo,'branch','--show-current').decode().strip()=='main','expected main');support.git(args.repo,'merge-base','--is-ancestor',support.FROZEN,'HEAD')
    args.out_root.mkdir(parents=True,exist_ok=True);out=P(tempfile.mkdtemp(prefix=PREFIX+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=args.out_root))
    rep={'status':'HOLD','technical_only':True,'scientific_seeds_used':0,'scientific_metrics_computed':False,'heldout_outcomes_passed_to_R':False,'methods':list(METHODS),'technical_cells':list(CELLS),'bundle_manifest_files':manifest_count,'rows':[],'source_commits':support.COMMITS,'local_self_test':args.local_self_test}
    try:
        previous=prior_reports(args.archive_dir)
        with tempfile.TemporaryDirectory(prefix='p6_joint_technical_') as t0:
            tmp=P(t0);grid,old,tech,b,c,e=historical(args,tmp);torch=old.init_torch();rep['fixture_tests']=fixtures(old,tmp);rep['proposed_registry']=registry(old,grid,args,out)
            # Same 10 author files as r03; do not export to the review package.
            if 'application/analysis.R' not in support.VENDOR['POTL']:support.VENDOR['POTL'].append('application/analysis.R')
            v=tmp/'vendor';rep['vendor_files']=support.vendor_capture(support.archive_path(args.intake),v);need(len(rep['vendor_files'])==10,'vendor count')
            ep=v/'POTL/source/application/EM.cpp';observed=prior_adapter.instrument(ep.read_bytes());(ep.parent/'EM_observed.cpp').write_bytes(observed);rep['POTL_observed_cpp_sha256']=sha(observed)
            need(rep['POTL_observed_cpp_sha256']==previous['other']['POTL_observed_cpp_sha256'],'POTL observer mismatch')
            cache=tmp/'cache';cache.mkdir();env=dict(os.environ);env['R_LIBS_USER']=os.pathsep.join(str(p) for p in (HOME/'Documents/P6_R_LIBS_06C',HOME/'Documents/P6_R_LIBS_4_6') if p.exists())
            lock={}
            for i in CELLS:
                print('TECHNICAL CELL',i,flush=True);st=time.monotonic();case=tmp/f'cell{i:02d}';case.mkdir()
                with old.warning_counts() as wc:
                    d=grid.generate(b,e,i,1501000000+i,1521000000+100*i+3);grid.validate_generated(d,i)
                    pred,rec,meta=python_models(grid,old,tech,c,d,torch,i)
                    inp=case/'inputs';support.csv_inputs(d,inp);del d
                    prev_u=next(x for x in previous['utility']['cells'] if x['cell']==f'TECH06C_{i:03d}')
                    # Reference Mac vs Mac only. Linux numeric env is not identical.
                    if not args.local_self_test:
                        need(all((rec[k]['status']=='VALID_TECHNICAL_FIT')==(prev_u['methods'][k]['status']=='PASS') for k in NEW_METHODS),'prior Python availability changed')
                        need((rec['M4_UTILITY_GATE']['reason']=='VALID_EVIDENCE')==prev_u['methods']['M4_UTILITY_GATE']['valid_evidence'],'prior gate evidence status changed')
                    if not args.local_self_test:
                        wd=case/'weights';meta['independent_weights']=rtl.create_weights(inp,wd,i)
                        rr=case/'rtl';rr.mkdir();seed=1542000000+100*i
                        r_run(['Rscript','--vanilla',str(rtl.R),str(v),str(inp),str(wd),str(rr),str(seed)],env,out/f'cell{i:02d}_CoxRTL.log',300)
                        rt,arr,checks=rtl.parse_outputs(rr,seed,wd);meta['rtl_pair_checks']=checks
                        old_rt=previous['rtl']['rows'][i]
                        for m,k in RTL_MAP.items():
                            rec[k]=rt['rows'][m];need(rec[k]['status']==old_rt['rows'][m]['status'],'prior RTL status changed')
                            if m in arr:
                                beta,score=arr[m];ref=previous['rtl_predictions'][i];need(np.array_equal(beta,ref[m+'_beta']) and np.array_equal(score,ref[m+'_score']),'prior RTL prediction not bit-exact')
                                pred[k]=score;rec[k]['prior_prediction_bit_exact']=True
                        ev=rtl.get_X(inp)[2]
                        for offset,method,k in ((1,'CoxTL_LGD','COXTL_LGD'),(2,'POTL_FULL','POTL')):
                            print('  ',method,flush=True);p=case/method;p.mkdir();rs=seed+offset
                            r_run(['Rscript','--vanilla',str(BRIDGE),str(v),str(inp),method,str(rs),str(p/'R_REPORT.json'),str(cache),str(i)],env,out/f'cell{i:02d}_{method}.log',3600 if method=='POTL_FULL' else 300)
                            before=next(q for q in previous['other']['rows'] if q['cell']==i and q['method']==method)
                            q,score=bridge_read(p,method,i,rs,before,ev);rec[k]=q
                            if score is not None:pred[k]=score
                meta['warning_counts']=old.warn_rows(wc);meta['technical_data_seed']=1501000000+i
                meta['seconds']=time.monotonic()-st;methods=OLD_METHODS+NEW_METHODS if args.local_self_test else METHODS
                name=f'cell{i:02d}';folder=out/name;lock[name]=write_draw(old,folder,pred,rec,meta,methods)
                rep['rows'].append({'cell':i,'method_statuses':{k:x['status'] for k,x in rec.items()},'available':len(pred),'seconds':meta['seconds'],'gate':rec['M4_UTILITY_GATE']});support.write(out/'REPORT.json',rep)
                print('  RECORDED',len(pred),'of',len(methods),'prediction arrays',flush=True)
            methods=OLD_METHODS+NEW_METHODS if args.local_self_test else METHODS
            need(lock=={f'cell{i:02d}':verify_draw(out/f'cell{i:02d}',methods) for i in CELLS},'technical lock replay')
            old.dump(out/'TECH_PREDICTION_MANIFEST.json',{'technical_only':True,'rows':lock,'methods':list(methods),'scientific_metrics_computed':False})
            rep['status']='PASS_LOCAL_PYTHON_ONLY_NO_R_NO_SCIENTIFIC_FITS' if args.local_self_test else 'PASS_06C_SIM_JOINT_PREDICTION_PREFLIGHT_ONLY_HOLD_FREEZE'
    except Exception:
        rep['status']='HOLD_JOINT_PREDICTION_PREFLIGHT';rep['error']=traceback.format_exc();print(rep['error'],file=sys.stderr)
    support.write(out/'REPORT.json',rep)
    # Preserve exact own adapter sources, not vendor sources.
    for line in (HERE/'SHA256SUMS.txt').read_text().splitlines():
        _,n=line.split('  ',1);dest=out/'code'/n;dest.parent.mkdir(exist_ok=True);shutil.copyfile(HERE/n,dest)
    dest=support.package(out);print(rep['status']);print('REVIEW_ZIP:',dest)
    if sys.platform=='darwin':subprocess.run(['open','-R',str(dest)],check=False)
    return 0 if rep['status'].startswith('PASS') else 1

if __name__=='__main__':raise SystemExit(main())
