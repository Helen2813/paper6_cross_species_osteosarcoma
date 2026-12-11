#!/usr/bin/env python3
"""Technical-only density objective certificate. No model performance or scientific roots.
Independent proximal solver is a diagnostic, not a silent replacement of author nlm.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse, pathlib, json, tempfile, subprocess, shutil, hashlib, warnings, sys, zipfile
from datetime import datetime,timezone
sys.dont_write_bytecode=True
import numpy as np
import P6_06C_SIM_COMPARATOR_SMOKE_r01 as support
from collections import Counter
P=pathlib.Path; HERE=P(__file__).resolve().parent
PREFIX='P6_06C_SIM_COXRTL_DENSITY_CERTIFICATE_R02'
R=HERE/'P6_06C_SIM_COXRTL_DENSITY_CERTIFICATE_r02.R'
TOL=1e-6

def need(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def inputs(x,ref):return np.column_stack((np.ones(len(x)),x)),np.column_stack((np.ones(len(ref)),ref))
def smooth(A,B,t):
    with np.errstate(over='ignore',invalid='ignore'):
        v=np.exp(A@t);f=float(v.mean()-B.mean(axis=0)@t+0.25*(t@t));g=A.T@v/len(A)-B.mean(axis=0)+0.5*t
    return f,g
def residual(g,t):
    return np.where(t==0,np.maximum(np.abs(g)-.5,0),np.abs(g+.5*np.sign(t)))
def certificate(A,B,t):
    f,g=smooth(A,B,t); rr=residual(g,t)
    return float(f+.5*np.abs(t).sum()),float(np.max(rr)),float(rr@rr) # strong convexity mu=.5 => suboptimality <= ||r||^2

def solve(A,B):
    t=np.zeros(A.shape[1]);L=1.;n=0
    for n in range(1,20001):
        obj,kkt,gap=certificate(A,B,t)
        if kkt<=1e-8: return t,{'objective':obj,'kkt_inf':kkt,'gap_upper_bound':gap,'iterations':n-1}
        f,g=smooth(A,B,t);need(np.isfinite(f) and np.isfinite(g).all(),'nonfinite solver state')
        L=max(L/1.1,1e-8)
        for _ in range(100):
            y=t-g/L;u=np.sign(y)*np.maximum(np.abs(y)-.5/L,0);d=u-t;fu,_=smooth(A,B,u)
            if np.isfinite(fu) and fu<=f+g@d+L/2*(d@d)+1e-13:break
            L*=2
        else:raise RuntimeError('line search failed')
        t=u
    raise RuntimeError('proximal solver failed KKT')
def weights(A,t):
    w=np.exp(A@t);w=np.clip(w,*np.quantile(w,[.1,.9]));return w/w.mean()
def test():
    x=np.array([[-1.],[1.]]);A,B=inputs(x,x);t,s=solve(A,B);need(np.array_equal(t,[0,0]),'null')
    A,B=inputs(x,x+0.25);t,s=solve(A,B);need(np.array_equal(t,[0,0]),'inside subgradient')
    A,B=inputs(x,x+2);t,s=solve(A,B);need(s['kkt_inf']<1e-6 and t[1]>0 and s['objective']<1,'shift')
    need(certificate(A,B,np.zeros(2))[1]>1,'false zero')


# Cross-language arithmetic comparison tolerance is distinct from the optimizer KKT tolerance.
# Do not loosen the latter to make a failed author optimization pass.
CROSS_ATOL=1e-10
CROSS_RTOL=1e-10
PREVIOUS_FAILED_ARCHIVE_SHA='6162bf4c6c0fcacb2505d9fa8c226882ee0a2eea83aa7fbb5c200752995d16bb'
LABELS=('source_ind','target_ind','source_trans','target_trans','positive_control')

def binary_write(path,arr):
    arr=np.asarray(arr,dtype='<f8');need(np.isfinite(arr).all(),'nonfinite binary input')
    path.write_bytes(arr.tobytes(order='F'))

def binary_read(path,shape):
    data=path.read_bytes();need(len(data)==int(np.prod(shape))*8,'wrong binary length '+path.name)
    x=np.frombuffer(data,dtype='<f8').reshape(shape,order='F').copy()
    need(np.isfinite(x).all(),'nonfinite binary data '+path.name)
    return x

def maxdiff(a,b):
    a,b=np.asarray(a),np.asarray(b);need(a.shape==b.shape,'comparison shape mismatch')
    return float(np.max(np.abs(a-b)))

def agree(a,b):
    a,b=np.asarray(a),np.asarray(b)
    return bool(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all() and np.allclose(a,b,rtol=CROSS_RTOL,atol=CROSS_ATOL))

def prepare_X(d,inp):
    inp.mkdir();xs,xt,ev=[np.asarray(d['X_'+k],dtype=np.float64) for k in ('source','target_train','target_test')]
    names=('source_X','train_X','test_X')
    for name,x in zip(names,(xs,xt,ev)):
        need(x.ndim==2 and x.shape[1]==50 and np.isfinite(x).all(),'invalid features')
        binary_write(inp/(name+'.bin'),x)
        np.savetxt(inp/(name+'.csv'),x,delimiter=',',header=','.join('X%02d'%(j+1) for j in range(50)),comments='',fmt='%.17g')
    (inp/'shape.txt').write_text(' '.join(str(len(x)) for x in (xs,xt,ev))+'\n')
    need(set(p.name for p in inp.iterdir())=={name+s for name in names for s in ('.bin','.csv')}|{'shape.txt'},'X-only input firewall')
    mu=xt.mean(axis=0);sd=xt.std(axis=0);sd=np.where(sd<=1e-12,1,sd)
    return tuple((x-mu)/sd for x in (xs,xt,ev))

def get_pairs(xs,xt,ev,i):
    pairs={'source_ind':(xs,xt),'target_ind':(xt,xt),'source_trans':(xs,ev),'target_trans':(xt,ev)}
    if i==5:
        sh=xs.copy();sh[:,:3]+=2.5;pairs['positive_control']=(xs,sh)
    return pairs

def check_author(A,B,row,q,folder,label):
    row['author_meta']=q
    if q.get('status')!='RETURNED':
        row['author_status']='AUTHOR_OR_OBSERVER_ERROR';return
    p=A.shape[1];n=A.shape[0]
    def rvec(s,ln):return binary_read(folder/(label+'_'+s+'.bin'),(ln,))
    t=rvec('theta',p);w=rvec('weights',n);rg=rvec('gradient',p);rk=rvec('kkt',p);ro,rr,rz=rvec('scalars',3);lt=rvec('legacy_theta',p)
    ob,k,ga=certificate(A,B,t);_,g=smooth(A,B,t);kk=residual(g,t)
    lw=weights(A,t);z=row['zero_kkt_inf']
    lobj,lkkt,_=certificate(A,B,lt)
    checks={'objective':agree(ob,ro),'gradient':agree(g,rg),'kkt_vector':agree(kk,rk),'kkt_inf':agree(k,rr),'zero_kkt':agree(z,rz),'weights':agree(lw,w),'normalization':agree(w.mean(),1.0),'positive_weights':bool(np.all(w>0)), 'theta_zero_count':int(np.count_nonzero(t==0))==q.get('theta_zero_count'),'legacy_zero_mask':int(np.count_nonzero((lt==0)!=(t==0)))==q.get('legacy_changed_zero_mask')}
    row.update(author_theta_sha256=hashlib.sha256(t.astype('<f8').tobytes()).hexdigest(),author_weights_sha256=hashlib.sha256(w.astype('<f8').tobytes()).hexdigest(),
      author_theta_exact=[float(v).hex() for v in t],author_objective=ob,author_r_objective=float(ro),author_kkt_inf=k,author_r_kkt_inf=float(rr),author_gap_upper_bound=ga,author_objective_excess=float(ob-row['independent']['objective']),
      author_ess=float(w.sum()**2/(w@w)),author_max_abs_from_one=float(np.max(np.abs(w-1))),
      objective_abs_difference=abs(ob-ro),gradient_max_abs_difference=maxdiff(g,rg),kkt_max_abs_difference=maxdiff(kk,rk),weights_max_abs_difference=maxdiff(lw,w),
      legacy_theta_max_abs_difference=maxdiff(lt,t),legacy_zero_mask_changes=int(np.count_nonzero((lt==0)!=(t==0))),legacy_objective_abs_difference=abs(lobj-ro),legacy_kkt_abs_difference=abs(lkkt-rr),legacy_r01_check_would_fail=bool(abs(lobj-ro)>=1e-9 or abs(lkkt-rr)>=1e-9),
      max_weight_difference_vs_independent=float(np.max(np.abs(w-row.pop('_independent_weights')))),cross_checks=checks)
    row['cross_language_agreement']=all(checks.values())
    row['author_certified']=bool(row['cross_language_agreement'] and k<=TOL)
    row['author_status']='CERTIFIED' if row['author_certified'] else ('UNCERTIFIED_KKT' if row['cross_language_agreement'] else 'CROSS_LANGUAGE_MISMATCH')

def build_row(A,B,i,events,reg,null,label):
    t,diag=solve(A,B);w=weights(A,t);obj0,kkt0,_=certificate(A,B,np.zeros(len(t)))
    return {'cell':i,'events':events,'regime':'NULL_SOURCE_R2' if null else reg,'pair':label,'zero_kkt_inf':kkt0,'zero_objective':obj0,'independent':diag,'independent_ess':float(w.sum()**2/(w@w)),'independent_max_abs_from_one':float(np.max(np.abs(w-1))),'independent_theta_nonzero':int(np.count_nonzero(t)), '_independent_weights':w}

def tests():
    test()
    # Synthetic precision trap: rounding a tiny nonzero to exactly zero can change KKT residual by O(1).
    A,B=inputs(np.array([[-1.],[1.]]),np.array([[-1.],[1.]]));t=np.array([0.,1e-20]);lt=np.zeros(2)
    _,k,_=certificate(A,B,t);_,lk,_=certificate(A,B,lt)
    need(abs(k-lk)>.49,'tiny nonzero KKT test');need(agree(certificate(A,B,t)[0],certificate(A,B,lt)[0]),'near-zero objective')
    with tempfile.TemporaryDirectory() as td:
        f=P(td);x=np.arange(12,dtype=float).reshape(3,4)+.125
        binary_write(f/'matrix.bin',x);need(np.array_equal(x,binary_read(f/'matrix.bin',(3,4))),'column major roundtrip')
        binary_write(f/'theta.bin',t);need(np.array_equal(t,binary_read(f/'theta.bin',(2,))),'tiny nonzero exact roundtrip')
        try:binary_read(f/'matrix.bin',(2,4))
        except RuntimeError:pass
        else:raise RuntimeError('bad binary length accepted')
        row=build_row(A,B,0,10,'R0',False,'fixture')
        ob,kk,z=certificate(A,B,t)[0],certificate(A,B,t)[1],certificate(A,B,np.zeros(2))[1]
        _,g=smooth(A,B,t)
        for name,val in [('theta',t),('legacy_theta',lt),('weights',weights(A,t)),('gradient',g),('kkt',residual(g,t)),('scalars',[ob,kk,z])]:binary_write(f/('fixture_'+name+'.bin'),val)
        q={'status':'RETURNED','theta_zero_count':1,'legacy_changed_zero_mask':1,'code':3}
        check_author(A,B,row,q,f,'fixture')
        need(row['cross_language_agreement'] and row['legacy_r01_check_would_fail'] and not row['author_certified'],'exact vs legacy classification')
        row=build_row(A,B,0,10,'R0',False,'fixture');binary_write(f/'fixture_scalars.bin',[ob+.001,kk,z]);check_author(A,B,row,q,f,'fixture')
        need(row['author_status']=='CROSS_LANGUAGE_MISMATCH','detect objective mismatch')
    return {'proximal_analytic':4,'binary_roundtrip':2,'invalid_length':1,'tiny_nonzero_diagnostic':1,'objective_mismatch_detection':1}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=P,default=P.home()/'Documents/paper6_cross_species_osteosarcoma');ap.add_argument('--intake',type=P);ap.add_argument('--local-only',action='store_true');ap.add_argument('--source-export',type=P);ap.add_argument('--deps',type=P);ap.add_argument('--self-test',action='store_true');a=ap.parse_args();testcounts=tests()
    if a.self_test:
        print(json.dumps(testcounts));print('PASS_R02_ARTIFICIAL_TESTS');return
    warning_counts=Counter()
    def count_warning(message,category,filename,lineno,file=None,line=None):warning_counts[(category.__name__,str(message))]+=1
    warnings.showwarning=count_warning;warnings.simplefilter('always',RuntimeWarning)
    need(a.local_only or (a.source_export is None and a.deps is None),'alternate paths only in independent local test')
    if not a.local_only:
        need(shutil.which('Rscript') is not None,'Rscript unavailable');need(support.git(a.repo,'branch','--show-current').decode().strip()=='main','expected main');support.git(a.repo,'merge-base','--is-ancestor',support.FROZEN,'HEAD')
    root=P.home()/'P6_NEW_BENCHMARK_RUNS' if not a.local_only else P('/tmp');root.mkdir(exist_ok=True)
    out=P(tempfile.mkdtemp(prefix=PREFIX+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=root))
    rows=[];rep={'status':'HOLD','technical_only':True,'scientific_seeds_used':0,'scientific_metrics_computed':False,'local_only':a.local_only,'rows':rows,'cells':[], 'testcounts':testcounts,'kkt_threshold':TOL,'cross_atol':CROSS_ATOL,'cross_rtol':CROSS_RTOL,'previous_failed_archive_sha256':PREVIOUS_FAILED_ARCHIVE_SHA,'author_objective':'mean(exp(A theta))-mean(B theta)+0.25||theta||^2+0.5||theta||_1'}
    try:
        with tempfile.TemporaryDirectory() as td:
            tmp=P(td);v=tmp/'vendor';support.VENDOR={'CoxRTL':['9_density_opt.R','5_calculate_weights.R']};rep['vendor_files']=support.vendor_capture(support.archive_path(a.intake),v)
            grid,b,e=support.historical(a.repo,tmp/'scripts',a.source_export,a.deps)
            env=dict(os.environ);env['R_LIBS_USER']=os.pathsep.join(str(x) for x in (P.home()/'Documents/P6_R_LIBS_06C',P.home()/'Documents/P6_R_LIBS_4_6') if x.exists())
            for i,(events,reg,null) in enumerate(grid.GRID):
                d=grid.generate(b,e,i,1501000000+i,1521000000+100*i+3);grid.validate_generated(d,i)
                inp=tmp/('cell%02d'%i);pyxs,pyxt,pyev=prepare_X(d,inp)
                pairs=get_pairs(pyxs,pyxt,pyev,i);actual={};ro=tmp/('r%02d'%i);ro.mkdir();cell={'cell':i,'events':events,'regime':reg,'technical_data_seed':1501000000+i,'technical_aux_seed':1521000000+100*i+3}
                if not a.local_only:
                    try:
                        p=subprocess.run(['Rscript','--vanilla',str(R),str(v),str(inp),str(ro),str(i)],env=env,capture_output=True,text=True,timeout=90)
                        (out/('cell%02d_R.log'%i)).write_text(p.stdout+'\n--- STDERR ---\n'+p.stderr)
                        need(p.returncode==0 and (ro/'R_REPORT.json').exists(),'R probe failed rc='+str(p.returncode))
                        actual=json.loads((ro/'R_REPORT.json').read_text());need(set(actual)==set(pairs),'missing probe')
                        rs=[binary_read(ro/(nm+'_std.bin'),x.shape) for nm,x in zip(('source','train','test'),(pyxs,pyxt,pyev))]
                        cell['csv_conversion_max_abs']=binary_read(ro/'csv_conversion_max_abs.bin',(3,)).tolist()
                        cell['standardization_max_abs_difference']=[maxdiff(x,y) for x,y in zip(rs,(pyxs,pyxt,pyev))]
                        cell['standardization_agrees']=all(agree(x,y) for x,y in zip(rs,(pyxs,pyxt,pyev)))
                        # Objective and KKT compare on exactly the matrices used by R, not rounded/reconstructed ones.
                        pairs=get_pairs(*rs,i)
                        if i==5:
                            sh=binary_read(ro/'positive_control_ref.bin',rs[0].shape);cell['shift_control_agrees']=agree(sh,pairs['positive_control'][1]);pairs['positive_control']=(rs[0],sh)
                        cell['R_status']='RETURNED'
                    except Exception as exc:
                        cell['R_status']='ERROR';cell['R_error']=repr(exc);actual={};pairs=get_pairs(pyxs,pyxt,pyev,i)
                else:cell['R_status']='NOT_RUN_LOCAL_ONLY'
                rep['cells'].append(cell)
                for label,(x,ref) in pairs.items():
                    A,B=inputs(x,ref);row=build_row(A,B,i,events,reg,null,label)
                    if actual:
                        try:check_author(A,B,row,actual[label],ro,label)
                        except Exception as exc:row['author_status']='OBSERVER_READ_ERROR';row['author_error']=repr(exc)
                    else:row['author_status']='NOT_RUN' if a.local_only else 'R_CELL_ERROR'
                    row.pop('_independent_weights',None);rows.append(row)
                shutil.rmtree(inp);shutil.rmtree(ro)
                print('TECH_CELL',i,'completed',cell['R_status'],flush=True)
            need(len(rows)==81,'pair count');need(all(r['independent']['kkt_inf']<=1e-8 for r in rows),'independent certificate')
            if a.local_only:rep['status']='PASS_R02_LOCAL_INDEPENDENT_ONLY_R_NOT_RUN'
            elif all(c['R_status']=='RETURNED' and c.get('standardization_agrees') and c.get('shift_control_agrees',True) for c in rep['cells']) and all(r.get('cross_language_agreement',False) for r in rows):rep['status']='PASS_R02_CROSS_LANGUAGE_CERTIFICATE_ONLY_HOLD_SCIENTIFIC_FITS'
            else:rep['status']='HOLD_R02_CROSS_LANGUAGE_OR_OBSERVER_DIAGNOSTICS'
    except Exception as exc:
        rep['error']=repr(exc);rep['status']='HOLD_R02_DENSITY_CERTIFICATE'
    for r in rows:r.pop('_independent_weights',None)
    rep['summary']={label:{'pairs':sum(r['pair']==label for r in rows),'zero_kkt_failed':sum(r['pair']==label and r['zero_kkt_inf']>TOL for r in rows),'author_certified':sum(r['pair']==label and r.get('author_certified',False) for r in rows),'author_uncertified_kkt':sum(r['pair']==label and r.get('author_status')=='UNCERTIFIED_KKT' for r in rows),'cross_language_agree':sum(r['pair']==label and r.get('cross_language_agreement',False) for r in rows),'legacy_r01_check_would_fail':sum(r['pair']==label and r.get('legacy_r01_check_would_fail',False) for r in rows)} for label in LABELS}
    rep['python_warning_counts']=[{'category':k[0],'message':k[1],'n':v} for k,v in sorted(warning_counts.items())]
    for f in (P(__file__),R,HERE/'P6_06C_SIM_COMPARATOR_SMOKE_r01.py'):shutil.copyfile(f,out/f.name)
    support.write(out/'REPORT.json',rep);dest=support.package(out);print(rep['status']);print('REVIEW_ZIP:',dest)
    if sys.platform=='darwin':subprocess.run(['open','-R',str(dest)],check=False)
    if rep['status'].startswith('HOLD'):raise SystemExit(1)
if __name__=='__main__':main()
