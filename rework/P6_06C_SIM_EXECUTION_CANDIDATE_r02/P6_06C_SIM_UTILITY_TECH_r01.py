#!/usr/bin/env python3
"""06C technical-only utility gate: no scientific fits or held-out metrics."""
from __future__ import annotations
import os,sys
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
sys.dont_write_bytecode=True
import argparse,hashlib,importlib.util,importlib.metadata as md,json,subprocess,tempfile,time,traceback,zipfile,platform,resource
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from scipy.optimize import minimize,check_grad
from scipy.special import logsumexp
PREFIX='P6_06C_SIM_UTILITY_TECH'
BASE='7622f715a9ec8e83961f1975ff6944e72d6eacb6'; FROZEN='0a1a6e0fe458a15dedc6f88024b336e4d2bc667d'
FREEZE_SHA='5e2b0e7b6b10444347b1f6be6d4f33e659ef8dd8d41e5378d3adfa8c2d8366a3'; LOCK_SHA='c7825e6ebf1566b8a01c8a33e0e5093cd21705c2f068ed0f0d4faae7137f944a'
DEPS={'P6_06B_SIM_INTEGRATED_TECH_r01.py':'b2538c4dae1c79b0fbf3d5baa90811fa8507179b8e442223c553b4e91a281153','P6_06B_SIM_EXECUTION_CANDIDATE_r01.py':'7b64829d86bf12c45557a494d25b1909595d42cf082e9b772dfc6ea337e5b3e6','P6_06B_SIM_TECH_PREFLIGHT_r01.py':'068695ae87dfaf6e572bb45a672b357b4cd136f1020322371a752ed780de63aa','P6_06B_SIM_EVAL_CONTRACT_r01.py':'026ffb93c9ea63cd3262dce2c99c8801dd06104faa1cc9a0f2590bbf7b2151e8'}
OLD_RIDGE=None
LAM=(.001,.01,.1,1.,10.,100.); EXT=LAM+(1000.,10000.); MARGIN=1e-10

def need(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p,n):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def git(repo,*a):return subprocess.check_output(['git','-C',str(repo),*a])
def write(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def folds(e,seed,k):
    rng=np.random.default_rng(seed);f=np.full(len(e),-1,dtype=int)
    for v in (0,1):
        ids=rng.permutation(np.flatnonzero(e==v));f[ids]=np.arange(len(ids))%k
    need((f>=0).all() and all(e[f==i].sum()>=2 and e[f!=i].sum()>=2 for i in range(k)),'fold event support');return f

class Cox:
    def __init__(self,x,t,e,pf):
        self.x=np.asarray(x,dtype=float);self.t=np.asarray(t,dtype=float);self.e=np.asarray(e);self.pf=np.asarray(pf,dtype=float)
        need(self.x.ndim==2 and self.t.shape==self.e.shape==(len(self.x),) and self.pf.shape==(self.x.shape[1],),'shape')
        need(np.isfinite(self.x).all() and np.isfinite(self.t).all() and (self.t>0).all() and np.isin(self.e,[0,1]).all() and np.isin(self.pf,[0,1]).all(),'Cox inputs')
        ev=self.e==1;self.E=int(ev.sum());need(self.E>0,'no events');tt,self.d=np.unique(self.t[ev],return_counts=True);self.mask=self.t[None,:]>=tt[:,None];self.sx=self.x[ev].sum(axis=0)
    def ell(self,b):
        eta=self.x@b;return float(self.sx@b-self.d@logsumexp(np.where(self.mask,eta[None,:],-np.inf),axis=1))
    def obj(self,b,lam):
        eta=self.x@b;lr=np.where(self.mask,eta[None,:],-np.inf);lse=logsumexp(lr,axis=1);w=np.exp(lr-lse[:,None]);g=self.sx-(self.d@w)@self.x
        return -float(self.sx@b-self.d@lse)/self.E+.5*lam*float(np.dot(self.pf*b,b)),-g/self.E+lam*self.pf*b
    def fit_newton(self,lam):
        # Expanded-grid sensitivity only: fixed independent solver for the whole grid.
        need(np.all(self.pf==1) and lam>0,'Newton penalty contract')
        beta=np.zeros(self.x.shape[1]);eye=np.eye(len(beta))
        for it in range(100):
            value,g=self.obj(beta,lam);inf=float(np.max(np.abs(g)))
            if inf<=1e-10:return beta,inf
            eta=self.x@beta;lr=np.where(self.mask,eta[None,:],-np.inf);w=np.exp(lr-logsumexp(lr,axis=1)[:,None]);mu=w@self.x
            h=(self.x.T@((self.d@w)[:,None]*self.x)-mu.T@(self.d[:,None]*mu))/self.E+lam*eye
            step=np.linalg.solve(h,g);need(np.isfinite(step).all(),'SOLVER nonfinite Newton step')
            for k in range(30):
                cand=beta-step*(.5**k);cv,cg=self.obj(cand,lam)
                if np.isfinite(cv) and cv<=value+1e-12 and np.max(np.abs(cg))<inf:
                    beta=cand;break
            else:raise RuntimeError('SOLVER Newton line search')
        raise RuntimeError('SOLVER Newton iteration limit')
    def fit(self,lam):
        if OLD_RIDGE is not None and np.all(self.pf==1):
            try:
                beta,diag=OLD_RIDGE(self.x,self.t,self.e).fit(lam)
                return beta,diag['grad_inf']
            except ValueError as exc:
                if str(exc).startswith('RIDGE_SOLVER:'):raise RuntimeError('SOLVER '+str(exc)) from exc
                raise
        ids=np.flatnonzero(self.pf==0);need(len(ids)<=1,'unsupported penalty vector')
        if len(ids):
            s=self.x[:,ids[0]];need(s.std()>1e-12,'SOURCE_SCORE_CONSTANT');lo=hi=False
            for i in np.flatnonzero(self.e):
                r=s[self.t>=self.t[i]];lo|=bool(np.min(r)<s[i]);hi|=bool(np.max(r)>s[i])
            need(lo and hi,'SOURCE_SCORE_MONOTONE_OR_UNIDENTIFIED')
        opt=minimize(self.obj,np.zeros(self.x.shape[1]),args=(lam,),jac=True,method='L-BFGS-B',options={'maxiter':2000,'gtol':1e-8,'ftol':1e-12});v,g=self.obj(opt.x,lam);gn=float(np.max(np.abs(g)))
        need(opt.success and np.isfinite(opt.x).all() and np.isfinite(v) and gn<=1e-5,'SOLVER '+str(opt.message)+' gradient='+str(gn));return opt.x.copy(),gn

def design(x,other,source=None):
    x=np.asarray(x,dtype=float);other=np.asarray(other,dtype=float);mu=x.mean(axis=0);sd=x.std(axis=0);sd=np.where(sd<=1e-12,1.,sd);z=(x-mu)/sd;zo=(other-mu)/sd
    if source is not None:
        s,so=source(x,other);s=np.asarray(s,dtype=float);so=np.asarray(so,dtype=float);need(s.shape==(len(x),) and so.shape==(len(other),) and np.isfinite(s).all() and np.isfinite(so).all(),'score invalid');ss=s.std();need(ss>1e-12,'SOURCE_SCORE_CONSTANT');z=np.column_stack((z,(s-s.mean())/ss));zo=np.column_stack((zo,(so-s.mean())/ss))
    return z,zo
def split_design(x,tr,src):
    z,zo=design(x[tr],x[~tr],src);full=np.empty((len(x),z.shape[1]));full[tr]=z;full[~tr]=zo;return z,full

def tune(x,t,e,f,src=None,pen=True,lams=LAM):
    pf=np.ones(x.shape[1]+int(src is not None));scores=np.zeros(len(lams));grad=[]
    if src is not None and not pen:pf[-1]=0
    for k in sorted(set(f)):
        tr=f!=k;z,full=split_design(x,tr,src);a=Cox(z,t[tr],e[tr],pf);b=Cox(full,t,e,pf)
        for j,lam in enumerate(lams):
            co,g=(a.fit_newton(lam) if lams==EXT else a.fit(lam));scores[j]+=b.ell(co)-a.ell(co);grad.append(g)
    scores/=e.sum();need(np.isfinite(scores).all(),'CV nonfinite');j=max(i for i,s in enumerate(scores) if max(scores)-s<=MARGIN)
    z,_=design(x,x[:0],src);obj=Cox(z,t,e,pf);co,g=(obj.fit_newton(lams[j]) if lams==EXT else obj.fit(lams[j]));grad.append(g);return {'beta':co,'lambda':lams[j],'scores':scores,'fits':len(grad),'max_grad':max(grad)}
def validate(x,t,e,tr,fit,src):
    z,full=split_design(x,tr,src);pf=np.ones(z.shape[1]);b=fit['beta'];return Cox(full,t,e,pf).ell(b)-Cox(z,t[tr],e[tr],pf).ell(b)
def recoverable(exc):
    return isinstance(exc,RuntimeError) and str(exc).startswith(('SOURCE_SCORE_','SOLVER ','fold event support'))
def choose(d):return 'M3' if d is not None and np.isfinite(d) and d>MARGIN else 'M0'
def gate(x,t,e,src,seed):
    f=folds(e,seed,3);diff=[];nf=0
    try:
        for k in range(3):
            tr=f!=k;g=folds(e[tr],seed+1+k,2 if e.sum()==10 else 3);m0=tune(x[tr],t[tr],e[tr],g);m3=tune(x[tr],t[tr],e[tr],g,src,False);nf+=m0['fits']+m3['fits'];diff.append(validate(x,t,e,tr,m3,src)-validate(x,t,e,tr,m0,None))
        d=float(sum(diff)/e.sum());need(np.isfinite(d),'invalid gate evidence');return choose(d),nf,'VALID_EVIDENCE'
    except Exception as ex:
        if not recoverable(ex):raise
        return 'M0',nf,'INVALID_EVIDENCE:'+str(ex)

def fixtures(reference=False):
    rng=np.random.default_rng(1530000000);x=rng.normal(size=(60,5));t=np.ceil(rng.uniform(.1,4,len(x))*10)/10;e=(np.arange(len(x))%3!=0).astype(int);pf=np.array([1,1,1,1,0.]);a=Cox(x,t,e,pf);b=rng.normal(size=5)/5;tests=[]
    def ck(ok,name):need(ok,name);tests.append(name)
    ck(check_grad(lambda b:a.obj(b,1.)[0],lambda b:a.obj(b,1.)[1],b)<2e-6,'gradient');v,g=a.obj(b,1);w,h=a.obj(b,10);ck(abs(h[-1]-g[-1])<1e-12 and np.allclose(h[:-1]-g[:-1],9*b[:-1]),'penalty factor zero')
    manual=sum(float(x[i]@b-logsumexp(x[t>=t[i]]@b)) for i in np.flatnonzero(e));ck(abs(a.ell(b)-manual)<1e-10,'independent tied likelihood')
    f=folds(e,1530000001,3);score=lambda xx:xx[:,0]+.3*xx[:,1]**2;src=lambda tr,va:(score(tr),score(va));neg=lambda tr,va:(-score(tr),-score(va))
    q=tune(x[:,:4],t,e,f,src,False);r=tune(x[:,:4],t,e,f,neg,False);ck(q['lambda']==r['lambda'] and np.allclose(q['scores'],r['scores'],rtol=0,atol=1e-9) and np.allclose(q['beta'][:-1],r['beta'][:-1],atol=1e-8) and abs(q['beta'][-1]+r['beta'][-1])<1e-8,'sign invariance');ck(tune(x[:,:4],t,e,f,src,True)['fits']==19,'penalized sensitivity')
    nn=Cox(x,t,e,np.ones(5));n,_=nn.fit_newton(10000.);ck(np.max(np.abs(nn.obj(n,10000.)[1]))<=1e-10,'expanded-grid Newton stationary point')
    for xx,name in [(np.column_stack((x[:,:4],np.ones(len(x)))),'constant score'),(np.column_stack((x[:,:4],-np.arange(len(x)))),'monotone score')]:
        try:Cox(xx,np.arange(1,len(x)+1.),np.ones(len(x),int),pf).fit(1.)
        except RuntimeError as ex:ck('SOURCE_SCORE_' in str(ex),name)
        else:raise RuntimeError('did not reject '+name)
    ck([choose(v) for v in (None,-.01,0,MARGIN,2*MARGIN,.01)]==['M0','M0','M0','M0','M3','M3'],'gate thresholds');ee=np.array([1]*10+[0]*7);ff=folds(ee,1530000002,3);ck(all(len(set(folds(ee[ff!=i],1530000003+i,2)))==2 for i in range(3)),'nested 10 events')
    tr=f!=0;z,_=design(x[tr,:4],x[~tr,:4],src);zz,_=design(x[tr,:4],x[~tr,:4]+99,src);ck(np.array_equal(z,zz),'training transform isolation');ck(gate(x[:,:4],t,e,lambda tr,va:(np.ones(len(tr)),np.ones(len(va))),1530000010)[0]=='M0','invalid gate fallback')
    for case in (0,1):
        rng=np.random.default_rng(1530000100+case);xx=rng.normal(size=(120,4));risk=2*xx[:,0]**2 if case==0 else 2*xx[:,1];T=rng.exponential(np.exp(-np.clip(risk,-8,8)));C=rng.exponential(2,size=len(xx));tt=np.minimum(T,C)+.001;ee=(T<=C).astype(int);source=lambda tr,va:(tr[:,0]**2,va[:,0]**2)
        action,_,reason=gate(xx,tt,ee,source,1530000120+10*case);ck(reason=='VALID_EVIDENCE' and action==('M3' if case==0 else 'M0'),'synthetic positive utility' if case==0 else 'synthetic negative utility')
    if reference:
        from sksurv.linear_model import CoxPHSurvivalAnalysis
        from sksurv.util import Surv
        need(md.version('scikit-survival')=='0.23.1','reference version');y=Surv.from_arrays(e.astype(bool),t)
        for label,pen,lams,newton in [('unpenalized',pf,LAM,False),('penalized',np.ones(5),LAM,False),('expanded',np.ones(5),EXT,True)]:
            aa=Cox(x,t,e,pen)
            for lam in lams:
                b,_=(aa.fit_newton(lam) if newton else aa.fit(lam));ref=CoxPHSurvivalAnalysis(alpha=lam*e.sum()*pen,ties='breslow',n_iter=2000,tol=1e-12).fit(x,y).coef_;ck(np.max(np.abs(b-ref))<=1e-4 and abs(aa.obj(b,lam)[0]-aa.obj(ref,lam)[0])<=1e-8,'reference '+label+' '+str(lam))
    return tests

def technical(args,out,rep):
    global OLD_RIDGE
    deps=args.deps or args.repo/'rework'
    for n,h in DEPS.items():need(sha(deps/n)==h,'dependency hash '+n)
    m=load(deps/'P6_06B_SIM_INTEGRATED_TECH_r01.py','p6int06c');old=load(deps/'P6_06B_SIM_EXECUTION_CANDIDATE_r01.py','p6old06c');tech=load(deps/'P6_06B_SIM_TECH_PREFLIGHT_r01.py','p6tech06c')
    OLD_RIDGE=m.Breslow
    if not args.source_export:
        need(git(args.repo,'branch','--show-current').decode().strip()=='main','expected main');git(args.repo,'merge-base','--is-ancestor',FROZEN,'HEAD');rep['head']=git(args.repo,'rev-parse','HEAD').decode().strip();run=args.run;need(sha(run/'FREEZE.json')==FREEZE_SHA and sha(run/'PREDICTION_LOCK.json')==LOCK_SHA,'06B lock digest');rr=old.validate_registry(run);old.verify_lock(run,rr);rep['old_lock_rows_verified']=len(rr);print('06B_LOCK_ROWS_VERIFIED:',len(rr),flush=True)
    torch=old.init_torch();m.GRID=m.GRID+((80,'R0',False),(150,'R0',False));rep['unit_tests']=fixtures();rep['cells']=[]
    with tempfile.TemporaryDirectory(prefix='p6_06c_blobs_') as temp:
        folder=Path(temp)/'scripts';folder.mkdir();mods=[]
        for j,(n,h) in enumerate(tech.SOURCES.items()):
            raw=(args.source_export/'scripts'/n).read_bytes() if args.source_export else git(args.repo,'show',BASE+':scripts/'+n);p=folder/n;p.write_bytes(raw);need(sha(p)==h,'historical blob '+n);mods.append(load(p,'p6_hist06c_'+str(j)))
        b,c,e=mods
        for i,(events,reg,null) in enumerate(m.GRID):
            if args.local_range and not (args.local_range[0]<=i<args.local_range[1]):continue
            row={'cell':f'TECH06C_{i:03d}','events':events,'regime':'NULL_SOURCE_R2' if null else reg,'methods':{},'status':'HOLD'};rep['cells'].append(row);start=time.monotonic()
            with old.warning_counts() as wc:
                root=1501000000+i;ms=1511000000+1000*i;ss=1521000000+100*i;d=m.generate(b,e,i,root,ss+3);m.validate_generated(d,i);tr=tech.training_only(d);x,t,y=tr.X_target_train,tr.target_train_time,tr.target_train_event
                tick=time.monotonic();state,di=old.train_components(m,tech,c,tr,ms,ss+1,ss+2,torch);pred,fail=old.predict_components(c,state,di,d['X_target_test'],torch);row['old_methods']={'available':len(pred),'unavailable':fail,'seconds':time.monotonic()-tick};need('model' in state and 'ridge' in state,'source or baseline technical failure')
                model=state['model'];before=old.state_hash(model);mp=state['mp']
                def src(train,other):
                    with torch.no_grad():
                        a=torch.as_tensor(train,dtype=torch.float32).unsqueeze(0);aa=torch.as_tensor(other,dtype=torch.float32).unsqueeze(0);z,zo,_,_=c.standardize_train_test(a,aa);s=model(c.align_target_to_source(z,mp)).numpy()[0].copy();so=model(c.align_target_to_source(zo,mp)).numpy()[0].copy() if len(other) else np.empty(0,dtype=np.float32);return s,so
                s,so=src(x,d['X_target_test']);need(np.array_equal(s,state['risk_train']) and np.array_equal(so,pred['M1_POS']),'historical source identity');f=folds(y,ss+1,3);need(np.array_equal(f,state['ridge']['fold']),'historical final fold mismatch');results={}
                for name,sc,pen,lams in [('M3_TARGET_PLUS_SCORE',src,False,LAM),('M3_TARGET_PLUS_SCORE_PENALIZED',src,True,LAM),('M0_EXPANDED_RIDGE',None,True,EXT)]:
                    tick=time.monotonic()
                    try:
                        q=tune(x,t,y,f,sc,pen,lams);_,z=design(x,d['X_target_test'],sc);p=z@q['beta'];need(p.shape==(500,) and np.isfinite(p).all(),'nonfinite inference');results[name]=p;row['methods'][name]={'status':'PASS','seconds':time.monotonic()-tick,'fits':q['fits'],'max_grad':q['max_grad']}
                    except Exception as ex:
                        if not recoverable(ex):raise
                        row['methods'][name]={'status':'UNAVAILABLE','seconds':time.monotonic()-tick,'reason':str(ex)}
                tick=time.monotonic();action,nf,reason=gate(x,t,y,src,1531000000+100*i);selected=pred['M0_TUNED_RIDGE'] if action=='M0' else results.get('M3_TARGET_PLUS_SCORE');available=selected is not None and np.isfinite(selected).all();row['methods']['M4_UTILITY_GATE']={'status':'PASS' if available else 'UNAVAILABLE','seconds':time.monotonic()-tick,'nested_fits_completed':nf,'valid_evidence':reason=='VALID_EVIDENCE','reason':reason}
                need(old.state_hash(model)==before,'source mutation')
                if i in (0,5,19):
                    changed_s,_=src(x,np.zeros_like(d['X_target_test']));need(np.array_equal(changed_s,s),'outer test changed train source score');need(gate(x.copy(),t.copy(),y.copy(),src,1531000000+100*i)==(action,nf,reason),'nested replay');row['gate_replay']='PASS'
                    q0=tune(x,t,y,f);r0=state['ridge'];need(q0['lambda']==r0['lambda'] and np.allclose(q0['scores'],r0['cv_scores'],rtol=0,atol=1e-10) and np.allclose(q0['beta'],r0['beta'],rtol=0,atol=1e-7),'original ridge mismatch: lambda='+str((q0['lambda'],r0['lambda']))+' CV='+str(np.max(np.abs(q0['scores']-r0['cv_scores'])))+' beta='+str(np.max(np.abs(q0['beta']-r0['beta']))));row['ridge_identity']='PASS'
                row['source_score_identity']='PASS';complete=len(pred)==8 and all(q['status']=='PASS' for q in row['methods'].values());row['status']=('PASS' if reason=='VALID_EVIDENCE' else 'PASS_DECLARED_FALLBACK' if reason.startswith('INVALID_EVIDENCE:SOURCE_SCORE_') else 'CHECK_METHOD_AVAILABILITY') if complete else 'CHECK_METHOD_AVAILABILITY';row['warnings']=old.warn_rows(wc)
            row['seconds']=time.monotonic()-start;row['process_peak_rss_bytes']=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)*(1 if sys.platform=='darwin' else 1024);print(row['cell'],events,row['regime'],row['status'],flush=True);write(out/'PARTIAL_REPORT.json',rep)
    if args.skip_reference:rep['reference']='NOT_RUN_LOCAL'
    else:
        p=subprocess.run([str(args.eval_python),str(Path(__file__).resolve()),'--reference-only'],capture_output=True,text=True);(out/'REFERENCE_STDOUT.txt').write_text(p.stdout);(out/'REFERENCE_STDERR.txt').write_text(p.stderr);need(p.returncode==0,'reference subprocess failed');rep['reference']=json.loads(p.stdout)
    good=len(rep['cells'])==20 and all(r['old_methods']['available']==8 and r['methods']['M4_UTILITY_GATE']['status']=='PASS' for r in rep['cells']);rep['status']='PASS_06C_SIM_UTILITY_TECH_ONLY_HOLD_COMPARATORS_AND_FREEZE' if good and not args.skip_reference and all(r['status'] in ('PASS','PASS_DECLARED_FALLBACK') for r in rep['cells']) else 'HOLD_06C_SIM_METHOD_AVAILABILITY_OR_REFERENCE'
    rep['technical_cells_completed']=len(rep['cells'])
    if not args.source_export:need(sha(args.run/'FREEZE.json')==FREEZE_SHA and sha(args.run/'PREDICTION_LOCK.json')==LOCK_SHA,'06B freeze changed')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path.home()/'Documents/paper6_cross_species_osteosarcoma');p.add_argument('--run',type=Path,default=Path.home()/'P6_NEW_BENCHMARK_RUNS/P6_06B_SIM_SCIENTIFIC_20261209T215557Z_eihens7s');p.add_argument('--out-root',type=Path,default=Path.home()/'P6_NEW_BENCHMARK_RUNS');p.add_argument('--eval-python',type=Path,default=Path.home()/'.venvs/p6_06b_eval/bin/python');p.add_argument('--source-export',type=Path);p.add_argument('--deps',type=Path);p.add_argument('--skip-reference',action='store_true');p.add_argument('--local-range',nargs=2,type=int); p.add_argument('--reference-only',action='store_true');a=p.parse_args()
    if a.local_range:need(a.source_export and a.skip_reference and 0<=a.local_range[0]<a.local_range[1]<=20,'local range is only for local exported-code testing')
    if a.reference_only:print(json.dumps({'tests':fixtures(True),'status':'PASS_ARTIFICIAL_REFERENCE_ONLY'}));return 0
    a.out_root.mkdir(parents=True,exist_ok=True);out=Path(tempfile.mkdtemp(prefix=PREFIX+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.out_root));rep={'status':'HOLD','scientific_seeds_used':0,'scientific_metrics_computed':False,'script_sha256':sha(__file__),'python':sys.version,'platform':platform.platform(),'packages':{k:md.version(k) for k in ('numpy','scipy','torch','pandas')},'technical_data_roots':[1501000000+i for i in range(20)],'modern_comparators':'NOT_IMPLEMENTED_IN_THIS_STAGE','expanded_grid_solver':'independent Newton, all eight lambdas; no change to original M0','draft_sha256':'e1712f288efe58b9b16649a413631089a5756e0e0e4cf47134a4436da75bc0f9'}
    try:technical(a,out,rep)
    except Exception as ex:rep['status']='HOLD_06C_SIM_TECH_ERROR';rep['error']=str(ex);(out/'ERROR.txt').write_text(traceback.format_exc());print(traceback.format_exc(),file=sys.stderr)
    write(out/'REPORT.json',rep);(out/Path(__file__).name).write_bytes(Path(__file__).read_bytes());files=sorted(x for x in out.iterdir() if x.is_file());(out/'SHA256SUMS.txt').write_text(''.join(f'{sha(x)}  {x.name}\n' for x in files));z=out/(out.name+'_review.zip')
    with zipfile.ZipFile(z,'x',compression=zipfile.ZIP_DEFLATED) as zz:
        for f in files+[out/'SHA256SUMS.txt']:zz.write(f,f.name)
    print(rep['status']);print('REVIEW_ZIP:',z);return 0 if rep['status'].startswith('PASS') else 1
if __name__=='__main__':raise SystemExit(main())
