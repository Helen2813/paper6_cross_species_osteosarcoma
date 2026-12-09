#!/usr/bin/env python3
"""Paper 6 amended 06B-SIM, technical integration only. No scientific execution mode.
Uses committed r02 draft, historical blobs, and two already validated environments.
No generated-model held-out metric is computed or exported. Registry is metadata only.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.metadata as md, importlib.util, json, os, platform, subprocess, sys, tempfile, traceback, warnings, zipfile, time
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from scipy.optimize import minimize, check_grad
from scipy.special import logsumexp

PREFIX='P6_06B_SIM_INTEGRATED_TECH'
BASE='7622f715a9ec8e83961f1975ff6944e72d6eacb6'
DRAFT_COMMIT='b832ab612f8283ea6b9eb78c928c2d2b9b4e6fe1'
AMEND='P6_PROTOCOL_06B_SIM_DESIGN_AMENDMENT_DRAFT_r02.md'
AMEND_SHA='1beb7b19a90011828d600c8850e4e5a396112f1e50b9af49e9779250401ebf7a'
TECH='P6_06B_SIM_TECH_PREFLIGHT_r01.py'
EVAL='P6_06B_SIM_EVAL_CONTRACT_r01.py'
EXPECTED={TECH:'068695ae87dfaf6e572bb45a672b357b4cd136f1020322371a752ed780de63aa',EVAL:'026ffb93c9ea63cd3262dce2c99c8801dd06104faa1cc9a0f2590bbf7b2151e8'}
GRID=tuple([(e,r,False) for e in (10,29,40) for r in ('R0','R2','R4','R5')]+[(e,r,False) for e in (80,150) for r in ('R2','R4')]+[(29,'R2',True),(150,'R2',True)])
LAMBDAS=(.001,.01,.1,1.,10.,100.)
METHODS=('M0_HIST_B0','M0_TUNED_RIDGE','M1_POS','M1_NEG','M1_TRAIN_SIGN','M1_SIGN_FIXED05','M1_SIGN_CONF','M2_HIST_A1')
CONTRASTS=(('M1_TRAIN_SIGN','M0_TUNED_RIDGE'),('M1_SIGN_CONF','M0_TUNED_RIDGE'),('M1_SIGN_CONF','M1_TRAIN_SIGN'),('M2_HIST_A1','M1_TRAIN_SIGN'),('M0_TUNED_RIDGE','M0_HIST_B0'),('M1_SIGN_FIXED05','M0_TUNED_RIDGE'),('M1_POS','M0_TUNED_RIDGE'),('M1_NEG','M0_TUNED_RIDGE'),('M2_HIST_A1','M0_TUNED_RIDGE'),('M1_TRAIN_SIGN','M0_HIST_B0'))

def require(ok,msg):
    if not bool(ok): raise ValueError(msg)
def sha(data): return hashlib.sha256(data).hexdigest()
def write_json(path,obj): path.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n')
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod); return mod
def git(repo,*args): return subprocess.check_output(['git','-C',str(repo),*args])
def checked_module(name):
    path=Path(__file__).resolve().parent/name
    require(sha(path.read_bytes())==EXPECTED[name],'module sha mismatch: '+name)
    return load(path,'p6_'+name.split('.')[0])
def scaler(x):
    x=np.asarray(x,dtype=float); require(x.ndim==2 and np.isfinite(x).all(),'bad X')
    mu=x.mean(axis=0); sd=x.std(axis=0); sd=np.where(sd<=1e-12,1.,sd)
    return mu,sd

class Breslow:
    def __init__(self,x,t,e):
        self.x=np.asarray(x,dtype=float); t=np.asarray(t,dtype=float); e=np.asarray(e)
        require(self.x.ndim==2 and t.ndim==e.ndim==1 and len(t)==len(e)==len(self.x),'shape')
        require(np.isfinite(self.x).all() and np.isfinite(t).all() and (t>0).all() and np.isin(e,[0,1]).all(),'invalid Cox input')
        ev=e.astype(bool); self.E=int(ev.sum()); require(self.E>0,'no events')
        tt,self.d=np.unique(t[ev],return_counts=True); self.mask=t[None,:]>=tt[:,None]; self.sumx=self.x[ev].sum(axis=0)
    def ell_grad(self,beta):
        eta=self.x@beta; log_risk=np.where(self.mask,eta[None,:],-np.inf)
        lse=logsumexp(log_risk,axis=1); weights=np.exp(log_risk-lse[:,None])
        ell=float(self.sumx@beta-self.d@lse)
        grad=self.sumx-(self.d@weights)@self.x
        return ell,grad
    def objective(self,beta,lam):
        ell,g=self.ell_grad(beta)
        return -ell/self.E+lam*float(beta@beta)/2,-g/self.E+lam*beta
    def fit(self,lam):
        require(lam>0,'lambda')
        opt=minimize(self.objective,np.zeros(self.x.shape[1]),args=(lam,),jac=True,method='L-BFGS-B',options={'maxiter':2000,'gtol':1e-8,'ftol':1e-12})
        value,g=self.objective(opt.x,lam); inf=float(np.max(np.abs(g)))
        require(opt.success and np.isfinite(opt.x).all() and np.isfinite(value) and np.isfinite(inf) and inf<=1e-5,'RIDGE_SOLVER: '+str(opt.message)+' gradient='+str(inf))
        return opt.x.copy(),{'iterations':int(opt.nit),'grad_inf':inf,'message':str(opt.message)}

def folds(e,seed):
    e=np.asarray(e); require(np.isin(e,[0,1]).all(),'invalid event')
    rng=np.random.default_rng(seed); f=np.full(len(e),-1,dtype=int)
    for level in (0,1):
        ids=rng.permutation(np.flatnonzero(e==level)); f[ids]=np.arange(len(ids))%3
    for k in range(3): require(np.any(e[f==k]==1) and np.any(e[f!=k]==1),'fold event support')
    require((f>=0).all(),'unassigned fold')
    return f

def tuned_ridge(x,t,e,seed):
    x,t,e=np.asarray(x,dtype=float),np.asarray(t),np.asarray(e); f=folds(e,seed)
    scores=np.zeros(len(LAMBDAS)); info=[]
    for k in range(3):
        tr=f!=k; mu,sd=scaler(x[tr]); z=(x-mu)/sd
        a=Breslow(z[tr],t[tr],e[tr]); full=Breslow(z,t,e)
        for j,lam in enumerate(LAMBDAS):
            beta,diag=a.fit(lam); scores[j]+=full.ell_grad(beta)[0]-a.ell_grad(beta)[0]; info.append(diag)
    scores/=int(e.sum()); require(np.isfinite(scores).all(),'CV nonfinite')
    best=max(scores); j=max(i for i,v in enumerate(scores) if best-v<=1e-10)
    mu,sd=scaler(x); beta,diag=Breslow((x-mu)/sd,t,e).fit(LAMBDAS[j]); info.append(diag)
    return {'beta':beta,'mu':mu,'sd':sd,'lambda':LAMBDAS[j],'fold':f,'cv_scores':scores,'solver':info}

def score_weights(t,e):
    t,e=np.asarray(t,dtype=float),np.asarray(e); require(t.ndim==e.ndim==1 and len(t)==len(e),'score shape')
    require(np.isfinite(t).all() and (t>0).all() and np.isin(e,[0,1]).all(),'score input')
    w=e.astype(float)
    for tt,d in zip(*np.unique(t[e==1],return_counts=True)):
        m=t>=tt; w[m]-=d/m.sum()
    return w

def confidence(t,e,risk,c,seed,nperm=999):
    z=np.asarray(risk,dtype=float); require(z.ndim==1 and len(z)==len(t) and np.isfinite(z).all(),'bad risk')
    require(c is None or np.isfinite(c) and 0<=c<=1,'bad C')
    sd=z.std()
    if c is None or c==.5 or sd<=1e-12:
        return {'action':'M0','reason':'UNINFORMATIVE','p':None,'U':None}
    z=(z-z.mean())/sd; w=score_weights(t,e); u=float(w@z); rng=np.random.default_rng(seed)
    # Absolute-score comparison includes numerical ties within 1e-12.
    count=sum(abs(float(w@rng.permutation(z)))>=abs(u)-1e-12 for _ in range(nperm))
    p=(count+1)/(nperm+1); sign='POS' if c>.5 else 'NEG'
    if abs(u)<=1e-12 or ((u>0)!=(sign=='POS')): action,reason='M0','DIRECTION_DISAGREEMENT'
    elif p>.05: action,reason='M0','INSUFFICIENT_SIGN_EVIDENCE'
    else: action,reason=sign,'TRANSFER'
    return {'action':action,'reason':reason,'p':p,'U':u}

def independent_ell(x,t,e,beta):
    eta=x@beta; return sum(float(eta[i]-logsumexp(eta[t>=t[i]])) for i in np.flatnonzero(e))

def toy():
    rng=np.random.default_rng(1519000000); x=rng.normal(size=(90,4)); beta=np.array([.9,-.6,.3,0.]); times=rng.exponential(np.exp(-x@beta)); cens=rng.exponential(2.,size=len(x)); t=np.minimum(times,cens)+.001; e=(times<=cens).astype(int)
    # Explicit tied risk sets in all reference calculations.
    return x,np.ceil(t*30)/30,e

def unit_tests(tech):
    count=0
    def ck(ok,msg):
        nonlocal count
        require(ok,msg); count+=1
    x,t,e=toy(); b=Breslow(x,t,e); v=np.array([.7,-.2,.4,.1]); l,g=b.ell_grad(v)
    ck(abs(l-independent_ell(x,t,e,v))<1e-10,'independent Breslow ties')
    ck(check_grad(lambda q:b.objective(q,.1)[0],lambda q:b.objective(q,.1)[1],v)<1e-6,'finite difference gradient')
    ck(np.isfinite(b.objective(v*500,.01)[0]),'extreme eta stability')
    fit,diag=b.fit(.1); ck(diag['grad_inf']<=1e-5,'ridge optimum'); ck(b.objective(fit,.1)[0]<b.objective(np.zeros(4),.1)[0],'objective improved')
    ck(fit[0]>0 and fit[1]<0,'known signal direction fixture')
    z=np.column_stack([x,np.ones(len(x))]); m,s=scaler(z); ck(s[-1]==1 and np.all((z-m)[:,-1]==0),'constant scaler')
    f=folds(e,1519000001); ck(np.array_equal(f,folds(e,1519000001)),'split reproducibility')
    ck(all(max(np.bincount(f[e==i],minlength=3))-min(np.bincount(f[e==i],minlength=3))<=1 for i in (0,1)),'stratified fold balance')
    a=tuned_ridge(x,t,e,1519000001); aa=tuned_ridge(x,t,e,1519000001)
    ck(a['lambda']==aa['lambda'] and np.array_equal(a['beta'],aa['beta']),'CV replay'); ck(len(a['solver'])==19,'all prescribed fits')
    # Recompute grouped CV on a distinct loop and independently implemented likelihood.
    ref=[]
    for lam in LAMBDAS:
        val=0.
        for k in range(3):
            tr=f!=k; mu,sd=scaler(x[tr]); xx=(x-mu)/sd; beta,_=Breslow(xx[tr],t[tr],e[tr]).fit(lam)
            val+=independent_ell(xx,t,e,beta)-independent_ell(xx[tr],t[tr],e[tr],beta)
        ref.append(val/e.sum())
    ck(np.allclose(ref,a['cv_scores'],atol=1e-10,rtol=0),'grouped CV independent check')
    risk=x[:,0]; zz=(risk-risk.mean())/risk.std(); w=score_weights(t,e)
    direct=sum(zz[i]-zz[t>=t[i]].mean() for i in np.flatnonzero(e)); ck(abs(w@zz-direct)<1e-10,'score statistic ties')
    c=tech.harrell_strict(t,e,risk,np); seed=1519000002; out=confidence(t,e,risk,c,seed); rev=confidence(t,e,-risk,1-c,seed)
    ck(out==confidence(t,e,risk,c,seed),'permutation replay'); ck(out['p']==rev['p'] and abs(out['U']+rev['U'])<1e-10,'permutation sign reversal')
    rng=np.random.default_rng(seed); u=abs(direct); exc=0
    for _ in range(999):
        pz=rng.permutation(zz); uperm=sum(pz[i]-pz[t>=t[i]].mean() for i in np.flatnonzero(e)); exc+=abs(uperm)>=u-1e-12
    ck(out['p']==(exc+1)/1000,'independent permutation p'); ck(confidence(t,e,np.ones(len(x)),.5,seed)['action']=='M0','constant scores')
    ck(confidence(t,e,risk,None,seed)['action']=='M0','undefined C'); ck(confidence(t,e,risk,1-c,seed)['action']=='M0','disagreement fallback')
    # Exact null fixture: each constant-at-risk covariate group cancels; no direction.
    tt=np.ones(6); ee=np.ones(6,dtype=int); rr=np.arange(6.)
    ck(np.max(np.abs(score_weights(tt,ee)))<=1e-12 and confidence(tt,ee,rr,.6,seed)['action']=='M0','zero score null fixture')
    return count

def reference_tests():
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.metrics import concordance_index_ipcw
    from sksurv.util import Surv
    require(md.version('scikit-survival')=='0.23.1','reference version')
    ev=checked_module(EVAL); counts=ev.metric_fixture_tests(True); x,t,e=toy(); y=Surv.from_arrays(e.astype(bool),t)
    # Same unnormalised objective: -ell + E*lambda*||beta||^2/2.
    ridge=0
    for lam in LAMBDAS:
        b=Breslow(x,t,e); beta,_=b.fit(lam)
        ref=CoxPHSurvivalAnalysis(alpha=float(e.sum())*lam,ties='breslow',n_iter=2000,tol=1e-12).fit(x,y)
        require(np.isfinite(ref.coef_).all() and np.max(np.abs(beta-ref.coef_))<=1e-4,'RIDGE_REFERENCE_COEF '+str(lam))
        require(abs(b.objective(beta,lam)[0]-b.objective(ref.coef_,lam)[0])<=1e-8,'RIDGE_REFERENCE_OBJECTIVE '+str(lam)); ridge+=1
    # Eight-method routing and envelope arithmetic on artificial fixed scores ONLY.
    tr=np.array([1.,2.,3.,4.,5.]); er=np.array([1,0,1,1,1]); te=np.array([1.,3.,6.]); ee=np.array([1,1,0]); pos=np.array([3.,1.,2.]); base=np.array([3.,2.,1.]); historic=np.array([1.,1.,1.]); scores=dict(zip(METHODS,[historic,base,pos,-pos,-pos,base,base,pos]))
    out=official_scores(ev,tr,er,te,ee,scores,concordance_index_ipcw,Surv)
    require(out['status']=='PASS' and abs(out['uno']['M1_POS']+out['uno']['M1_NEG']-1)<1e-12,'integrated metric symmetry')
    require(out['sign_regret']>=0 and out['confidence_regret']>=0 and out['utility_pm']<=0,'envelope fixture')
    # No supported test events: must not switch horizon.
    out2=official_scores(ev,tr,er,te+100,ee,scores,concordance_index_ipcw,Surv); require(out2['status']=='NO_POSITIVE_WEIGHT_COMPARABLE_PAIRS','unsupported metric fixture')
    return {'old_metric_tests':counts,'ridge_reference':ridge,'integrated_metric_fixtures':2,'status':'PASS_ARTIFICIAL_REFERENCE_ONLY','reference':md.version('scikit-survival'),'python':sys.version,'packages':{k:md.version(k) for k in ('numpy','pandas','scipy','scikit-survival','scikit-learn','ecos')}}

def official_scores(ev,train_t,train_e,test_t,test_e,pred,reference,Surv):
    require(set(pred)==set(METHODS),'method set')
    require(np.array_equal(pred['M1_NEG'],-pred['M1_POS']),'negation')
    s=ev.evaluation_support(train_t,train_e,test_t,test_e)
    if s.status!='PASS': return {'status':s.status,'tau':s.tau,'uno':{m:None for m in METHODS}}
    tr=Surv.from_arrays(np.asarray(train_e,dtype=bool),np.asarray(train_t,dtype=float)); te=Surv.from_arrays(np.asarray(test_e,dtype=bool),np.asarray(test_t,dtype=float)); values={}
    for m in METHODS:
        our=ev.uno_on_support(s,pred[m]); v=float(reference(tr,te,np.asarray(pred[m],dtype=float),tau=s.tau,tied_tol=ev.TOL)[0]); require(np.isfinite(v) and abs(v-our)<=1e-12,'UNO_REFERENCE_MISMATCH '+m); values[m]=v
    p,n,m0=values['M1_POS'],values['M1_NEG'],values['M0_TUNED_RIDGE']; require(abs(p+n-1)<=1e-12,'UNO sign symmetry'); pm=max(p,n); pm0=max(pm,m0)
    return {'status':'PASS','tau':s.tau,'uno':values,'pm':pm,'pm0':pm0,'utility_pm':pm-m0,'sign_regret':pm-values['M1_TRAIN_SIGN'],'confidence_regret':pm0-values['M1_SIGN_CONF']}

def registry(b,manifest,out):
    rows=[]; explicit=[]; root_ids=[]
    for i,(events,reg,null) in enumerate(GRID):
        for r in range(500):
            flat=500*i+r; root=1200000000+10000*i+r; mb=1300000000+1000*flat; new=1600000000+100*flat
            row=(f'SIM06_{i:03d}',events,'NULL_SOURCE_R2' if null else reg,r,root,mb+20,mb+100,new+1,new+2,new+3 if null else '')
            rows.append(row); explicit.extend(v for v in row[4:] if isinstance(v,int)); root_ids.append(root)
    boot=[(f'SIM06_{i:03d}',j,a,z,1400000000+1000*i+j) for i in range(18) for j,(a,z) in enumerate(CONTRASTS)]; explicit.extend(x[-1] for x in boot)
    require(len(rows)==9000 and len(set(explicit))==len(explicit),'scientific explicit seed collision')
    old=[]
    with open(manifest,newline='') as h:
        for row in csv.DictReader(h,delimiter='\t'):
            i=int(row['scenario_index']); old.extend(b.stable_seed(20260831,i,r) for r in range(int(row['replicates'])))
    require(len(old)==21600 and len(set(old))==21600,'historical roots')
    old.extend(930000000+i*10000+r for i in range(12) for r in range(500))
    # 05c/05e2 archived explicit base/offset formulas; conservative superset.
    old.extend(20260901+i*100003+off for i in range(180) for off in (0,10,20,30,100,200,300,900))
    old.extend(range(930777001,930778001)); old.extend(range(931300001,931301001)); old.extend((1,1600000000))
    require(not set(explicit).intersection(old),'known archived seed collision')
    tech_seeds=[v for i in range(18) for v in (1501000000+i,1511000000+1000*i+20,1511000000+1000*i+100,1521000000+100*i+1,1521000000+100*i+2,1521000000+100*i+3)]
    require(len(set(tech_seeds))==len(tech_seeds) and not set(tech_seeds).intersection(explicit) and not set(tech_seeds).intersection(old),'technical collision')
    # Child stream namespace audit is identity (root, spawn_key), not a proof of PRNG output disjointness.
    require(len(set(root_ids))==9000 and len({(r,(k,)) for r in root_ids for k in range(5)})==45000,'child identity collision')
    for filename,head,rs in [('CANDIDATE_SEED_REGISTRY.tsv',('cell','events','regime','replicate','data_root','target_model_seed','source_model_seed','split_seed','permutation_seed','null_source_seed'),rows),('CANDIDATE_BOOTSTRAP_REGISTRY.tsv',('cell','index','method','reference','seed'),boot)]:
        with (out/filename).open('x',newline='') as h:
            wr=csv.writer(h,delimiter='\t',lineterminator='\n'); wr.writerow(head); wr.writerows(rs)
    return {'rows':len(rows),'explicit_seeds':len(explicit),'known_historical_root_count':27600,'known_explicit_collision_count':0,'child_stream_identities':45000,'child_spawn_keys':[0,1,2,3,4],'bootstrap_rows':len(boot),'status':'CANDIDATE_NAMESPACE_CHECK_ONLY','limitation':'Known archived 05b/05c/05e2 formulas and specified 05e bootstrap bands only; not all historical or other runs; no proof of disjoint random draws. No candidate RNG instantiated.'}

def generate(b,e,i,seed,null_seed):
    events,reg,null=GRID[i]; name,frac,ret,flip=next(r for r in e.REGIMES if r[0].startswith(reg+'_'))
    scenario={'target_events':events,'transferable_fraction':frac,'effect_concordance':ret,'sign_flip_fraction':flip,'covariance_shift_strength':0.,'target_censor_fraction':.4,'mapping_error_fraction':0.,'source_prior_state':'P0_CORRECT'}
    d=b.generate_full_replicate(seed,scenario,target_test_n=500)
    # Null changes the source outcome mechanism only; preserve the parent truth separately.
    if null:
        before={k:sha(np.asarray(v).tobytes()) for k,v in d.items() if k not in ('source_time','source_event','source_event_time_latent','source_censor_scale','beta_source')}
        parent=d['beta_source'].copy(); zero=np.zeros_like(parent); t,ev,latent,scale=b.exact_event_survival(np.random.default_rng(null_seed),d['X_source'],zero,124,b.SOURCE_BASELINE_HAZARD)
        d.update(beta_source=zero,source_time=t,source_event=ev,source_event_time_latent=latent,source_censor_scale=np.asarray([scale],dtype=np.float64))
        require(np.any(parent!=0) and np.all(d['beta_source']==0) and all(sha(np.asarray(d[k]).tobytes())==v for k,v in before.items()),'null target preservation')
        require(np.count_nonzero(d['beta_target'])>0,'null target signal'); d['parent_beta_source']=parent
    return d

def validate_generated(d,i):
    events,reg,null=GRID[i]; n=round(events/.6)
    for k,v in d.items(): require(np.asarray(v).dtype.kind in 'biufc' and np.isfinite(v).all(),'nonfinite '+k)
    for p,nn,ne in [('source',186,124),('target_train',n,events),('target_test',500,300)]:
        x,t,e=d['X_'+p],d[p+'_time'],d[p+'_event']; require(x.shape==(nn,50) and t.shape==e.shape==(nn,) and (t>0).all() and np.isin(e,[0,1]).all() and e.sum()==ne,'DGP shape/events '+p)
    require(np.array_equal(d['mapping_index'],np.arange(50)) and d['causal_mask'].sum()==10,'mapping/causal')
    bs,bt=d['beta_source'],d['beta_target']; ca=d['causal_mask'].astype(bool)
    require(np.all(bs[~ca]==0) and np.all(bt[~ca]==0),'noncausal')
    require(d['transportable_mask'].sum()=={'R0':50,'R2':25,'R4':0,'R5':0}[reg],'transportable count')
    if null: require(not np.any(bs) and np.any(bt),'null beta')
    elif reg in ('R0','R5'): require(np.all((bs[ca]*bt[ca]>0) if reg=='R0' else (bs[ca]*bt[ca]<0)),'orientation')
    elif reg=='R4': require(np.sum(bs*bt<0)==5 and np.count_nonzero(bt)==5,'R4')
    return n

def fit_all(tech,c,tr,model_seed,split_seed,perm_seed,torch):
    state=tech.fit(c,tr,model_seed,np,torch); digest=tech.fitted_digest(state,np)
    ridge=tuned_ridge(tr.X_target_train,tr.target_train_time,tr.target_train_event,split_seed)
    with torch.no_grad():
        x=(torch.as_tensor(tr.X_target_train,dtype=torch.float32).unsqueeze(0)-state['mu'])/state['sd']; xa=c.align_target_to_source(x,state['mp']); risk=state['model'](xa).numpy()[0].copy()
    hc=tech.harrell_strict(tr.target_train_time,tr.target_train_event,risk,np); sign,fixed=tech.decisions(hc)
    require(state['sign']==sign and state['abst']==fixed,'historical sign mismatch')
    conf=confidence(tr.target_train_time,tr.target_train_event,risk,hc,perm_seed)
    require(conf['action'] in ('M0',sign),'invalid confidence action')
    return state,ridge,sign,fixed,conf,digest

def infer(tech,c,fit,x,torch):
    state,ridge,sign,fixed,conf,digest=fit
    old=tech.predict(c,state,x,np,torch); tuned=((x-ridge['mu'])/ridge['sd'])@ridge['beta']
    pred={m:old[m] for m in ('M0_HIST_B0','M1_POS','M1_NEG','M1_TRAIN_SIGN','M2_HIST_A1')}; pred['M0_TUNED_RIDGE']=tuned
    pred['M1_SIGN_FIXED05']=tuned if fixed=='M0' else pred['M1_'+fixed]
    pred['M1_SIGN_CONF']=tuned if conf['action']=='M0' else pred['M1_'+conf['action']]
    require(set(pred)==set(METHODS) and all(v.shape==(len(x),) and np.isfinite(v).all() for v in pred.values()),'prediction invalid')
    require(tech.fitted_digest(state,np)==digest,'frozen state mutated')
    return pred

def fit_digest(fit):
    _,ridge,sign,fixed,conf,digest=fit; h=hashlib.sha256(digest.encode())
    for k in ('beta','mu','sd','fold','cv_scores'): h.update(ridge[k].tobytes())
    h.update(json.dumps([ridge['lambda'],sign,fixed,conf],sort_keys=True).encode()); return h.hexdigest()

def run(args,out,report):
    import torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    tech=checked_module(TECH); checked_module(EVAL)
    report['environment']={'python':sys.version,'platform':platform.platform(),'packages':{k:md.version(k) for k in ('numpy','pandas','scipy','torch')},'cpu_threads':1,'deterministic':True}
    if args.source_export:
        report['mode']='LOCAL_EXPORT_TEST_NOT_GIT'; require(sha((Path(__file__).parent/AMEND).read_bytes())==AMEND_SHA,'amendment sha'); manifest=args.source_export/'simulations/05b/scenario_recipe_manifest.tsv'
    else:
        report['mode']='LOCAL_GIT'; require(git(args.repo,'branch','--show-current').decode().strip()=='ieee-rework','wrong branch'); git(args.repo,'merge-base','--is-ancestor',DRAFT_COMMIT,'HEAD'); report['head']=git(args.repo,'rev-parse','HEAD').decode().strip()
        for rel,expected in [(f'protocols/{AMEND}',AMEND_SHA)]+[(f'rework/{k}',v) for k,v in EXPECTED.items()]:
            require(sha((args.repo/rel).read_bytes())==expected and sha(git(args.repo,'show',DRAFT_COMMIT+':'+rel))==expected,'committed file mismatch '+rel)
        manifest=out/'HISTORICAL_RECIPE_MANIFEST.tsv'; manifest.write_bytes(git(args.repo,'show',BASE+':simulations/05b/scenario_recipe_manifest.tsv'))
    raw=manifest.read_bytes(); require(sha(raw)=='137e858b045668918e64506b5290669114373e4695b44ba6b1a8b7ef0e34aaab','recipe manifest git blob sha'); normalized=raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'); require(sha(normalized)=='2f2a11ee1f158c20dbf311269062599af150715753f3769a173259cf8023cf74','recipe manifest historical CRLF sha'); report['recipe_manifest_identity']='PASS_GIT_BLOB_AND_FROZEN_CRLF'
    report['new_unit_tests']=unit_tests(tech)
    with tempfile.TemporaryDirectory(prefix='p6integrated_') as d:
        b,c,e=tech.verify_source(args,Path(d),report)
        report['registry']=registry(b,manifest,out)
        report['cells']=[]
        for i,(events,reg,null) in enumerate(GRID):
            start=time.monotonic(); row={'cell':f'TECH_AMEND_{i:03d}','events':events,'regime':'NULL_SOURCE_R2' if null else reg,'status':'HOLD'}; report['cells'].append(row)
            data_seed=1501000000+i; ms=1511000000+1000*i; ss=1521000000+100*i
            dgp=generate(b,e,i,data_seed,ss+3); row['n_train']=validate_generated(dgp,i); tr=tech.training_only(dgp)
            fit=fit_all(tech,c,tr,ms,ss+1,ss+2,torch); locked=fit_digest(fit); pred=infer(tech,c,fit,dgp['X_target_test'],torch)
            require(fit_digest(fit)==locked,'inference mutation')
            if i in (0,17):
                changed={k:dgp[k].copy() for k in tech.TrainingOnly.__dataclass_fields__}; changed.update(X_target_test=np.zeros_like(dgp['X_target_test']),target_test_time=np.ones_like(dgp['target_test_time']),target_test_event=1-dgp['target_test_event'])
                repeat=fit_all(tech,c,tech.training_only(changed),ms,ss+1,ss+2,torch); require(fit_digest(repeat)==locked,'fit replay or forbidden input isolation'); infer(tech,c,repeat,changed['X_target_test'],torch); require(fit_digest(repeat)==locked,'replay mutation'); row['replay_isolation']='PASS'
            row.update(status='PASS',ridge_fits=len(fit[1]['solver']),max_gradient_inf=max(v['grad_inf'] for v in fit[1]['solver']),methods_finite=len(pred),null_target_preserved=null,elapsed_seconds=round(time.monotonic()-start,3))
            print(row['cell'],events,row['regime'],'PASS_TECH_ONLY',flush=True)
    if not args.skip_reference:
        require(args.eval_python.is_file(),'evaluation python missing')
        p=subprocess.run([str(args.eval_python),str(Path(__file__).resolve()),'--reference-only'],capture_output=True,text=True)
        (out/'REFERENCE_STDOUT.txt').write_text(p.stdout); (out/'REFERENCE_STDERR.txt').write_text(p.stderr)
        require(p.returncode==0,'reference subprocess failed; see logs'); result=json.loads(p.stdout); require(result['status']=='PASS_ARTIFICIAL_REFERENCE_ONLY','reference status'); report['reference_tests']=result
    else: report['reference_tests']={'status':'NOT_RUN_LOCAL_ONLY'}
    report['status']='PASS_06B_SIM_INTEGRATED_TECH_ONLY_HOLD_SCIENTIFIC_FITS' if not args.skip_reference and not args.source_export else 'PASS_LOCAL_TECH_ONLY_HOLD_MAC_REFERENCE_OR_GIT'

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',type=Path,default=Path.home()/'Documents/paper6_cross_species_osteosarcoma'); p.add_argument('--out-root',type=Path,default=Path.home()/'P6_NEW_BENCHMARK_RUNS'); p.add_argument('--eval-python',type=Path,default=Path.home()/'.venvs/p6_06b_eval/bin/python'); p.add_argument('--source-export',type=Path); p.add_argument('--skip-reference',action='store_true'); p.add_argument('--reference-only',action='store_true'); args=p.parse_args()
    if args.reference_only:
        print(json.dumps(reference_tests(),allow_nan=False)); return 0
    require(not args.skip_reference or args.source_export is not None,'reference mandatory on Mac git run')
    args.out_root.mkdir(parents=True,exist_ok=True); out=Path(tempfile.mkdtemp(prefix=PREFIX+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=args.out_root))
    report={'status':'HOLD_INTEGRATED_TECH','scientific_seed_count_used':0,'scientific_fits_authorized':False,'generated_model_metrics_opened':False,'heldout_predictions_exported':False,'historical_main_called':False,'protocol_status':'DRAFT_NOT_FROZEN','draft_commit':DRAFT_COMMIT,'amendment_sha256':AMEND_SHA,'module_sha256':EXPECTED,'script_sha256':sha(Path(__file__).read_bytes())}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always',RuntimeWarning)
        try: run(args,out,report)
        except Exception as exc: report['error']=repr(exc); (out/'ERROR.txt').write_text(traceback.format_exc()); print('HOLD:',repr(exc),file=sys.stderr)
    report['warning_counts']=dict(Counter(str(w.message) for w in seen)); write_json(out/'WARNINGS.json',[{'message':str(w.message),'file':Path(w.filename).name,'line':w.lineno,'category':w.category.__name__} for w in seen]); write_json(out/'SUMMARY.json',report)
    (out/Path(__file__).name).write_bytes(Path(__file__).read_bytes()); files=sorted(p for p in out.iterdir() if p.is_file()); (out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p.read_bytes())}  {p.name}\n' for p in files))
    zpath=out/(out.name+'_review.zip')
    with zipfile.ZipFile(zpath,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for f in files+[out/'SHA256SUMS.txt']: z.write(f,f.name)
    with zipfile.ZipFile(zpath) as z: require(z.testzip() is None,'archive corruption')
    print(report['status']); print('REVIEW_ZIP:',zpath); return 0 if report['status'].startswith('PASS_') else 1
if __name__=='__main__': raise SystemExit(main())
