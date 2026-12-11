#!/usr/bin/env python3
"""Technical end-to-end CoxRTL adapter, using only reserved technical roots.
Compare returned original-author predictions (flag density certification separately)
and predictions obtained with the independent certified solver, with identical author
transfer-learning calls. No test outcomes are exported to R or metrics evaluated.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse, hashlib, json, pathlib, shutil, subprocess, sys, tempfile, time, traceback, warnings, zipfile
from collections import Counter
from datetime import datetime, timezone
sys.dont_write_bytecode=True
import numpy as np
import P6_06C_SIM_COMPARATOR_SMOKE_r01 as support
import P6_06C_SIM_COXRTL_DENSITY_CERTIFICATE_r02 as cert
P=pathlib.Path; HOME=P.home(); HERE=P(__file__).resolve().parent
PREFIX='P6_06C_SIM_COXRTL_FULL_ADAPTER_TECH_R01'
R=HERE/'P6_06C_SIM_COXRTL_FULL_ADAPTER_r01.R'
CERT_SHA='9088a11dd17b405d8d60e2f71ea7d5753d737fe5d512061686822e596dbd8f80'
SUPPORT_SHA='713543b0a3ef31891fd2b0ac70e9a8a9099ad76bd1bd8516f43a625024179b09'
PREVIOUS_SHA='c033e98b2ed1fad6343a274dfa233bfc1ebac21036e9787061588ce6ff516e51'
PREVIOUS_NAME='P6_06C_SIM_COXRTL_DENSITY_CERTIFICATE_R02_20261210T210337Z_lna7zb34_review.zip'
MODES=('NAIVE','AUTHOR_IND','AUTHOR_TRANS','CERTIFIED_IND','CERTIFIED_TRANS')
SUCCESS={'VALID_TECHNICAL_FIT','RETURNED_UNCERTIFIED_DENSITY'}
need=support.require; sha=support.sha

def check_dependencies():
    need(sha((HERE/'P6_06C_SIM_COXRTL_DENSITY_CERTIFICATE_r02.py').read_bytes())==CERT_SHA,'density module SHA')
    need(sha((HERE/'P6_06C_SIM_COMPARATOR_SMOKE_r01.py').read_bytes())==SUPPORT_SHA,'support SHA')
    need(R.is_file(),'R adapter missing')

def prior_report(path):
    if path is None:
        matches=sorted(support.ROOT.rglob(PREVIOUS_NAME))+sorted((HOME/'Downloads').glob(PREVIOUS_NAME))
        path=next((p for p in matches if p.is_file() and sha(p.read_bytes())==PREVIOUS_SHA),None)
    need(path is not None and sha(P(path).read_bytes())==PREVIOUS_SHA,'verified r02 density review not found; use --certificate-review PATH')
    with zipfile.ZipFile(path) as z:
        need(z.testzip() is None,'certificate archive CRC')
        man=dict((n,h) for h,n in (l.split('  ',1) for l in z.read('SHA256SUMS.txt').decode().splitlines()))
        need(set(man)==set(z.namelist())-{'SHA256SUMS.txt'} and all(sha(z.read(n))==h for n,h in man.items()),'certificate manifest')
        r=json.loads(z.read('REPORT.json'))
    need(r['status']=='PASS_R02_CROSS_LANGUAGE_CERTIFICATE_ONLY_HOLD_SCIENTIFIC_FITS' and len(r['rows'])==81 and r['scientific_seeds_used']==0 and not r['scientific_metrics_computed'],'unexpected certificate report')
    return {(x['cell'],x['pair']):x for x in r['rows']}

def get_X(inp):
    xs,xt,ev=[np.loadtxt(inp/name,delimiter=',',skiprows=1) for name in ('source.csv','target_train.csv','technical_eval_X_only.csv')]
    need(xs.shape[1]==xt.shape[1]==52 and ev.shape==(500,50),'input columns')
    xs=xs[:,:50];xt=xt[:,:50];mu=xt.mean(axis=0);sd=xt.std(axis=0);sd=np.where(sd<=1e-12,1.,sd)
    return tuple((x-mu)/sd for x in (xs,xt,ev))

def create_weights(inp,dest,i,prior=None):
    dest.mkdir(); xs,xt,ev=get_X(inp)
    pairs=cert.get_pairs(xs,xt,ev,i);pairs.pop('positive_control',None)
    rec={}
    for label,(x,ref) in pairs.items():
        A,B=cert.inputs(x,ref); t,diag=cert.solve(A,B);w=cert.weights(A,t)
        for n,v in [('theta',t),('weights',w),('objective',[diag['objective']])]:cert.binary_write(dest/(label+'_'+n+'.bin'),v)
        v={'objective':diag['objective'],'kkt_inf':diag['kkt_inf'],'ess':float(w.sum()**2/(w@w)),'max_abs_from_one':float(np.max(np.abs(w-1))),'nonzero_theta':int(np.count_nonzero(t))}
        if prior is not None:
            old=prior[(i,label)];need(abs(v['objective']-old['independent']['objective'])<1e-10 and abs(v['ess']-old['independent_ess'])<1e-7,'prior independent certificate mismatch')
        rec[label]=v
    return rec

def compare_arrays(x,y):
    need(x.shape==y.shape,'array shape');return {'bit_exact':bool(np.array_equal(x,y)),'max_abs':float(np.max(np.abs(x-y))),'agree':bool(np.allclose(x,y,rtol=1e-9,atol=1e-10))}

def parse_outputs(folder,seed,weightsdir,prior=None,i=None):
    r=json.loads((folder/'R_REPORT.json').read_text()); need(r['seed']==seed and not r['heldout_outcomes_used'] and set(r['rows'])==set(MODES),'R report identity')
    arr={}; wts={}
    for mode,row in r['rows'].items():
        need(row['mode']==mode and not row['scientific_metrics_computed'],'mode/report mismatch')
        bp=folder/(mode+'_beta.bin');sp=folder/(mode+'_score.bin')
        if row['status'] in SUCCESS:
            arr[mode]=(cert.binary_read(bp,(50,)),cert.binary_read(sp,(500,)))
            row['beta_sha256']=sha(bp.read_bytes());row['score_sha256']=sha(sp.read_bytes())
        else: need(not bp.exists() and not sp.exists(),'failed fit left prediction arrays')
        if mode!='NAIVE' and 'source_weight' in row and 'target_weight' in row:
            suf='trans' if mode.endswith('TRANS') else 'ind'
            source=cert.binary_read(folder/(mode+'_source_weights.bin'),(186,))
            tb=weightsdir/('target_'+suf+'_weights.bin');target=cert.binary_read(folder/(mode+'_target_weights.bin'),(tb.stat().st_size//8,));wts[mode]=(source,target)
            if mode.startswith('CERTIFIED'):
                for v,l in [(source,'source_'),(target,'target_')]:need(cert.agree(v,cert.binary_read(weightsdir/(l+suf+'_weights.bin'),v.shape)),'R used different certified weights')
                need(row['density_certified'] is True,'certified mode not certified')
            elif prior is not None:
                for l,k in [('source_','source_weight'),('target_','target_weight')]:
                    old=prior[(i,l+suf)]; new=row[k];need(abs(new['objective']-old['author_objective'])<1e-9,'author density objective changed from r02');need(new['certified']==old['author_certified'],'author certificate classification changed')
    # Same fold RNG, same weights => same coefficient/score (up to tiny roundoff).
    checks=[]
    for a,b in [('AUTHOR_IND','CERTIFIED_IND'),('AUTHOR_TRANS','CERTIFIED_TRANS'),('NAIVE','AUTHOR_IND'),('NAIVE','AUTHOR_TRANS'),('NAIVE','CERTIFIED_IND'),('NAIVE','CERTIFIED_TRANS')]:
        if a not in arr or b not in arr:continue
        w0=wts.get(a,tuple(np.ones_like(x) for x in wts[b])) if b in wts else wts.get(a)
        w1=wts.get(b);need(w0 is not None and w1 is not None,'successful fit missing weights')
        same=all(np.array_equal(x,y) for x,y in zip(w0,w1)); d={'a':a,'b':b,'exact_same_weights':same,'coefficient':compare_arrays(arr[a][0],arr[b][0]),'score':compare_arrays(arr[a][1],arr[b][1])}
        if same:need(d['coefficient']['agree'] and d['score']['agree'],'same weights different fit')
        checks.append(d)
    return r,arr,checks

def selftests():
    res=cert.tests(); n=sum(res.values())
    a=np.array([1.,2.]);need(compare_arrays(a,a)['bit_exact'],'identical');need(not compare_arrays(a,a+1)['agree'],'different');n+=2
    with tempfile.TemporaryDirectory() as td:
        d=P(td);inp=d/'inputs';rng=np.random.default_rng(5);xs=rng.normal(size=(186,50));xt=rng.normal(size=(17,50));ev=rng.normal(size=(500,50));
        sample={'X_source':xs,'X_target_train':xt,'X_target_test':ev,'source_time':np.arange(1,187),'source_event':np.ones(186),'target_train_time':np.arange(1,18),'target_train_event':np.ones(17)}
        support.csv_inputs(sample,inp);w=create_weights(inp,d/'w',0);need(len(w)==4 and w['target_ind']['nonzero_theta']==0 and all(x['kkt_inf']<=1e-8 for x in w.values()),'technical weights');n+=1
        # Artificial output fixture: uncertified original still has a labelled score;
        # an identical-weight pair must agree, and altered coefficients must fail.
        f=d/'r';f.mkdir();seed=123; rows={}
        for m in MODES:
            status='RETURNED_UNCERTIFIED_DENSITY' if m=='AUTHOR_IND' else 'VALID_TECHNICAL_FIT'
            rr={'mode':m,'status':status,'scientific_metrics_computed':False,'density_certified':None if m=='NAIVE' else status=='VALID_TECHNICAL_FIT'}
            cert.binary_write(f/(m+'_beta.bin'),np.arange(50.));cert.binary_write(f/(m+'_score.bin'),np.arange(500.))
            if m!='NAIVE':
                suf='trans' if m.endswith('TRANS') else 'ind'
                for label,size in [('source',186),('target',17)]:
                    x=cert.binary_read(d/'w'/(label+'_'+suf+'_weights.bin'),(size,))
                    cert.binary_write(f/(m+'_'+label+'_weights.bin'),x)
                    rr[label+'_weight']={'objective':0.,'certified':rr['density_certified']}
            rows[m]=rr
        support.write(f/'R_REPORT.json',{'seed':seed,'heldout_outcomes_used':False,'rows':rows})
        _,arr,checks=parse_outputs(f,seed,d/'w');need(len(arr)==5 and len(checks)==6 and any(x['exact_same_weights'] for x in checks),'output fixture');n+=1
        cert.binary_write(f/'AUTHOR_IND_beta.bin',np.arange(50.)+1)
        try:parse_outputs(f,seed,d/'w')
        except RuntimeError:pass
        else:raise RuntimeError('different identical-weight coefficients accepted')
        n+=1
    return n

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=P,default=HOME/'Documents/paper6_cross_species_osteosarcoma');ap.add_argument('--intake',type=P);ap.add_argument('--certificate-review',type=P);ap.add_argument('--self-test',action='store_true');ap.add_argument('--source-export',type=P);ap.add_argument('--deps',type=P);a=ap.parse_args()
    check_dependencies();nt=selftests();need(a.self_test or (a.source_export is None and a.deps is None),'alternate paths restricted to tests')
    prior=prior_report(a.certificate_review);support.VENDOR={'CoxRTL':['9_density_opt.R','5_calculate_weights.R','7_transfer_learning.R']}
    if not a.self_test:
        need(shutil.which('Rscript') is not None,'Rscript unavailable');need(support.git(a.repo,'branch','--show-current').decode().strip()=='main','expected main');support.git(a.repo,'merge-base','--is-ancestor',support.FROZEN,'HEAD')
    with tempfile.TemporaryDirectory(prefix='p6_coxrtl_full_adapter_') as td:
        t=P(td);vendor=t/'vendor';captured=support.vendor_capture(support.archive_path(a.intake),vendor);grid,b,e=support.historical(a.repo,t/'scripts',a.source_export,a.deps)
        need(len(grid.GRID)==20,'grid mismatch'); warning_counts=Counter()
        def count_warning(msg,cat,filename,lineno,file=None,line=None):warning_counts[(cat.__name__,str(msg))]+=1
        warnings.showwarning=count_warning;warnings.simplefilter('always',RuntimeWarning)
        if a.self_test:
            for i in range(20):
                d=grid.generate(b,e,i,1501000000+i,1521000000+100*i+3);grid.validate_generated(d,i);inp=t/('input%02d'%i);support.csv_inputs(d,inp);wrec=create_weights(inp,t/('w%02d'%i),i,prior)
                if i in (0,5):
                    alt=t/('alt%02d'%i);shutil.copytree(inp,alt);x=np.loadtxt(alt/'technical_eval_X_only.csv',delimiter=',',skiprows=1);x[:,:3]+=2.5
                    np.savetxt(alt/'technical_eval_X_only.csv',x,delimiter=',',header=','.join('X%02d'%(j+1) for j in range(50)),comments='',fmt='%.17g')
                    ac=create_weights(alt,t/('aw%02d'%i),i)
                    need(all(ac[k]==wrec[k] for k in ('source_ind','target_ind')) and max(abs(ac[k]['max_abs_from_one']-wrec[k]['max_abs_from_one']) for k in ('source_trans','target_trans'))>1e-6,'counterfactual density isolation')
            print('PASS_PYTHON_SELFTESTS:',nt,'20/20 historical technical input and certificate comparisons; 2/2 altered test-X density checks');return
        root=support.ROOT;root.mkdir(exist_ok=True);out=P(tempfile.mkdtemp(prefix=PREFIX+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=root))
        for f in (P(__file__).resolve(),R,HERE/'P6_06C_SIM_COMPARATOR_SMOKE_r01.py',HERE/'P6_06C_SIM_COXRTL_DENSITY_CERTIFICATE_r02.py'):shutil.copyfile(f,out/f.name)
        rep={'stage':'COXRTL_FULL_ADAPTER_TECHNICAL_ONLY','status':'HOLD','scientific_seeds_used':0,'scientific_metrics_computed':False,'heldout_outcomes_passed_to_R':False,'planned_cells':20,'planned_variants_per_cell':5,'python_selftests':nt,'certificate_review_sha256':PREVIOUS_SHA,'vendor_files':captured,'source_commit':support.COMMITS['CoxRTL'],'rows':[],'isolation_checks':[],'main_head':support.git(a.repo,'rev-parse','HEAD').decode().strip()}
        env=dict(os.environ);env['R_LIBS_USER']=os.pathsep.join(str(x) for x in (HOME/'Documents/P6_R_LIBS_06C',HOME/'Documents/P6_R_LIBS_4_6') if x.exists())
        def run_R(inp,wd,rr,seed,label,prior0,i):
            rr.mkdir();st=time.monotonic()
            with (out/(label+'.log')).open('wb') as log:
                p=subprocess.run(['Rscript','--vanilla',str(R),str(vendor),str(inp),str(wd),str(rr),str(seed)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
            need(p.returncode==0 and (rr/'R_REPORT.json').is_file(),'R process failed: '+label)
            r0,arr,checks=parse_outputs(rr,seed,wd,prior0,i);r0['wall_seconds']=time.monotonic()-st;r0['paired_checks']=checks
            return r0,arr
        try:
            for i,(events,reg,null) in enumerate(grid.GRID):
                d=grid.generate(b,e,i,1501000000+i,1521000000+100*i+3);grid.validate_generated(d,i);inp=t/('input%02d'%i);support.csv_inputs(d,inp);del d
                wd=t/('w%02d'%i);wrec=create_weights(inp,wd,i,prior);seed=1542000000+100*i
                r0,arr=run_R(inp,wd,t/('R%02d'%i),seed,'cell%02d'%i,prior,i)
                r0.update(cell=i,events=events,regime='NULL_SOURCE_R2' if null else reg,technical_data_seed=1501000000+i,independent_weights=wrec)
                rep['rows'].append(r0);support.write(out/'REPORT.json',rep)
                # Save only synthetic coefficients and scores; never evaluation outcomes.
                if arr:np.savez_compressed(out/('technical_cell%02d_predictions.npz'%i),**{m+'_'+n:v for m,pair in arr.items() for n,v in zip(('beta','score'),pair)})
                print('CELL',i,{m:x['status'] for m,x in r0['rows'].items()},flush=True)
                if i in (0,5):
                    alt=t/('alternate%02d'%i);shutil.copytree(inp,alt);x=np.loadtxt(alt/'technical_eval_X_only.csv',delimiter=',',skiprows=1);x[:,:3]+=2.5
                    np.savetxt(alt/'technical_eval_X_only.csv',x,delimiter=',',header=','.join('X%02d'%(j+1) for j in range(50)),comments='',fmt='%.17g')
                    aw=t/('aw%02d'%i);ac=create_weights(alt,aw,i);r1,arr1=run_R(alt,aw,t/('AR%02d'%i),seed,'altered_X_cell%02d'%i,None,i)
                    chk={'cell':i,'artificial_shift_test_X_only':True,'alternate_rows':r1['rows'],'alternate_independent_weights':ac,'inductive_coefficient_checks':{},'transductive_weight_change':max(abs(ac[k]['max_abs_from_one']-wrec[k]['max_abs_from_one']) for k in ('source_trans','target_trans'))}
                    for m in ('NAIVE','AUTHOR_IND','CERTIFIED_IND'):
                        need(r0['rows'][m]['status']==r1['rows'][m]['status'],'inductive status depends on test X');need(m in arr and m in arr1,'missing inductive isolation fit')
                        q=compare_arrays(arr[m][0],arr1[m][0]);need(q['agree'],'inductive coefficient changed with test X');chk['inductive_coefficient_checks'][m]=q
                    need(chk['transductive_weight_change']>1e-6,'artificial shift did not exercise transductive weights');rep['isolation_checks'].append(chk)
                support.write(out/'REPORT.json',rep)
            need(len(rep['rows'])==20 and len(rep['isolation_checks'])==2,'incomplete technical audit')
            rep['counts']={m:dict(Counter(x['rows'][m]['status'] for x in rep['rows'])) for m in MODES}
            rep['status']='PASS_COXRTL_FULL_ADAPTER_TECH_ONLY_HOLD_SCIENTIFIC_FITS' if all(x['rows']['CERTIFIED_IND']['status']=='VALID_TECHNICAL_FIT' and x['rows']['CERTIFIED_TRANS']['status']=='VALID_TECHNICAL_FIT' for x in rep['rows']) else 'HOLD_COXRTL_CERTIFIED_FIT_REVIEW'
        except Exception:
            rep['status']='HOLD_COXRTL_FULL_ADAPTER_INTERRUPTED';rep['error']=traceback.format_exc();print(rep['error'],file=sys.stderr)
        rep['warning_counts']=[{'category':k[0],'message':k[1],'n':v} for k,v in sorted(warning_counts.items())];support.write(out/'REPORT.json',rep);dest=support.package(out);print(rep['status']);print('REVIEW_ZIP:',dest)
        if sys.platform=='darwin':subprocess.run(['open','-R',str(dest)],check=False)
        if rep['status'].startswith('HOLD'):raise SystemExit(1)

if __name__=='__main__':main()
