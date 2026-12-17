#!/usr/bin/env python3
"""Synthetic-only paired-platform reliability runner, multiworld technical candidate R03.
No clinical inputs. All scopes fixed and resumable; full scientific simulations remain
a proposal until reviewed. Separate immutable prediction and evaluation checkpoints.
"""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[v]='1'
import argparse, collections, concurrent.futures, fcntl, functools, hashlib, importlib.metadata as md, json, math, pathlib, platform, random, sys, tempfile, time, zipfile
import numpy as np
from p6_clinical_core import Hold, require, readonly, array_hash, json_hash, derived_seed
from p6_clinical_models import Breslow, LAMBDAS, confidence_gate
from p6_reliability_paired_candidate import Config, Arm, fit_reliability, fit_transform, fit_arm, _choose, _score
import P6_06B_SIM_EVAL_CONTRACT_r01 as H
import p6_clinical_eval_candidate as E
import p6_clinical_probability_r08 as P
from p6_clinical_generalization_candidate import fit_nonnegative_scale
from p6_clinical_calibration_candidate import calibration_slope
from p6_clinical_prediction_lock_candidate import M0,MF,POS,NEG,SIGN,GATE,METHODS

HERE=pathlib.Path(__file__).resolve().parent
PREFIX='P6_RELIABILITY_MULTIWORLD_RUNNER_R03'
ROOT=681773
SCENARIOS=('NULL','ALIGNED_RELIABLE_SIGNAL','LOW_RELIABILITY_SIGNAL','REVERSED_SIGNAL')
POPS=('ALL_CLEAN_70','PDAC_58','PDAC_SOURCE_STRICT_52','PDAC_SOURCE_STRICT_BOTH_REPORTED_45')
COUNTS=dict(zip(POPS,[(70,38),(58,32),(52,30),(45,26)]))
BUDGETS=(10,20,40,80,150,'FULL_POOL')
PANEL_SIZES={'A04_ANALOG':15034,'H02_ANALOG':15079}
ARMS=('STRUCTURAL_ALL','PAIRED_VARIABLE_ALL','TOP','BOTTOM','WEIGHTED')+tuple('RANDOM_%02d'%i for i in range(1,21))+tuple('SHUFFLE_%02d'%i for i in range(1,21))
DIRECTIONS=('ARRAY_TO_RNA','RNA_TO_ARRAY')
METRIC_METHODS=('TARGET_TRAINED','RAW_SOURCE','NEG_SOURCE','FORCED_SIGN','GATED')
POLICY={'min_pairs':10,'min_events':2,'calibration_min_events':10,'IBS':'DESCRIPTIVE_R08_FIXED_GRID','reference':'scikit-survival==0.23.1','primary_ipcw':'OUTER_POOL','other_ipcw':['FULL_COHORT','BUDGET'],'clinical_authorization':False,'null_scope':'WEIGHTED_ONLY_TECHNICAL_CANDIDATE_20_PER_DIRECTION','scientific_genes':'INVENTED_CANONICAL_ANALOGS_NOT_REAL_PANEL_IDENTITIES','cohort_sizes':'R04 aggregate only','fit_thresholds':'UNCHANGED_PINNED_RIDGE','gate_permutations':999,'uncertainty':'WORLD_IS_INDEPENDENT_UNIT_FOLDS_AND_PANELS_DEPENDENT','world_design':'TEN_INDEPENDENT_WORLDS_PER_SCENARIO_FIVE_OUTER_FOLDS_EACH','ibs_secondary':'R02_COMMON_SUBSET_OF_LOCKED_GRID','scale_sensitivity':'FIXED_NONNEGATIVE_RIDGE_ON_STANDARDIZED_RISK_LAMBDA1_EVENT_NORMALIZED_DESCRIPTIVE_ONLY','benchmark_worlds':'SEPARATE_IDS_1000_PLUS_NO_REUSE_IN_FULL'}

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def seed(*x):return int.from_bytes(hashlib.sha256(json.dumps([ROOT,*x],separators=(',',':')).encode()).digest()[:8],'big')
def rng(*x):return np.random.Generator(np.random.PCG64(seed(*x)))
def read(p):return json.loads(p.read_text())
def publish(p,obj):
    # Immutable no-replace link, with content fully fsynced before publication.
    p.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix='.tmp-')
    try:
        with os.fdopen(fd,'w') as f:json.dump(obj,f,sort_keys=True,allow_nan=False,separators=(',',':'));f.write('\n');f.flush();os.fsync(f.fileno())
        os.link(tmp,p)
    finally:
        os.unlink(tmp)
def confirm_or_write(p,obj):
    if p.exists():require(read(p)==obj,'HOLD_MANIFEST_MISMATCH:'+p.name)
    else:publish(p,obj)
def receipt(p,binding,key):
    x=read(p);require(x['binding']==binding and x['key']==key and json_hash(x['payload'])==x['payload_sha256'],'HOLD_CHECKPOINT_HASH:'+p.name);return x['payload']
def write_receipt(p,binding,key,payload):publish(p,{'binding':binding,'key':key,'payload_sha256':json_hash(payload),'payload':payload})
def code_binding():
    manifest=read(HERE/'ENGINE_SHA256.json')
    for name,digest in manifest.items():require(sha(HERE/name)==digest,'HOLD_ENGINE_HASH:'+name)
    require(sha(HERE/'P6_06B_SIM_EVAL_CONTRACT_r01.py')==E.PIN,'HOLD_HISTORICAL_EVAL_HASH')
    b=read(HERE/'R04_AGGREGATE_BINDING.json')
    require(b['review_sha256']=='d28a38631f514d75683d202d44955966b58a0c2ed20e36b05e64134a0d5259ca' and not b['clinical_authorization'],'HOLD_R04_BINDING')
    require({k:(v['donors'],v['events']) for k,v in b['candidate_counts'].items()}==COUNTS,'HOLD_R04_COUNTS')
    return {**manifest,pathlib.Path(__file__).name:sha(__file__),'R04_AGGREGATE_BINDING.json':sha(HERE/'R04_AGGREGATE_BINDING.json')}
def environment():
    return {'python':sys.version,'platform':platform.platform(),'machine':platform.machine(),'numpy':np.__version__,'scipy':md.version('scipy'),'threads':{k:os.environ[k] for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}}

@functools.lru_cache(maxsize=1)
def world(scenario,dimension,world_id):
    # Exact R04 aggregate sizes/events only. Invented patients and genes. A single
    # synthetic censor-scale calibration achieves 38 events; not a clinical DGP estimate.
    require(scenario in SCENARIOS and dimension in (48,15079),'HOLD_WORLD_CONFIG')
    q=rng('world',scenario,dimension,world_id);n=70;z=q.normal(size=(n,dimension))
    a=z+.25*q.normal(size=z.shape)
    corr=np.resize(np.array([.9,.75,.1,-.4]),dimension)
    signal=np.arange(8)
    if scenario=='LOW_RELIABILITY_SIGNAL':corr[signal]=.10
    elif scenario=='REVERSED_SIGNAL':corr[signal]=-.9
    else:corr[signal]=.9
    b=z*corr+q.normal(size=z.shape)*np.sqrt(1-corr*corr)
    lp=np.zeros(n) if scenario=='NULL' else z[:,signal]@np.resize(np.array([.38,-.31,.25,-.23]),8)
    et=q.exponential(1,size=n)*np.exp(-lp);ct=q.exponential(1,size=n);rat=np.sort(et/ct)
    threshold=float((rat[37]+rat[38])/2);ct=ct*threshold
    t=np.minimum(et,ct)*365+1;e=(et<=ct).astype(int);require(e.sum()==38,'HOLD_SYNTH_EVENT_COUNT')
    names=tuple('SYN%04d_%03d'%(world_id,i) for i in range(n));groups={POPS[0]:tuple(range(n))}
    # Stratified nested invented roster sampling fixes shape; no patient data.
    for label,prev in zip(POPS[1:],POPS[:-1]):
        nn,ee=COUNTS[label];idx=np.array(groups[prev]);r=rng('subgroup',scenario,dimension,world_id,label)
        chosen=np.r_[r.choice(idx[e[idx]==1],ee,replace=False),r.choice(idx[e[idx]==0],nn-ee,replace=False)]
        groups[label]=tuple(sorted(map(int,chosen)))
    for label,idx in groups.items():require((len(idx),int(e[list(idx)].sum()))==COUNTS[label],'HOLD_SYNTH_SUBGROUP')
    return a,b,t,e,names,groups

def stratified(idx,e,k,s):
    q=random.Random(s);out=[[] for _ in range(k)];offset=0
    for v in (0,1):
        z=sorted(i for i in idx if int(e[i])==v);q.shuffle(z)
        for j,i in enumerate(z):out[(offset+j)%k].append(i)
        offset=(offset+len(z))%k
    return [sorted(x) for x in out]
def allocation(groups,e,scenario,rep,fold,label,budget):
    parent=POPS[0] if label==POPS[0] else POPS[1]
    universe=set(groups[parent]);keep=set(groups[label]);alltest=stratified(universe,e,5,seed('outer',scenario,parent,rep))[fold]
    poolmaster=sorted(universe-set(alltest));test=sorted(set(alltest)&keep);pool=sorted(keep-set(test))
    ep=[i for i in poolmaster if e[i]];cp=[i for i in poolmaster if not e[i]]
    r=random.Random(seed('budget',scenario,parent,rep,fold));r.shuffle(ep);r.shuffle(cp)
    ep=[i for i in ep if i in keep];cp=[i for i in cp if i in keep];ne=int(e[list(keep)].sum());nc=len(keep)-ne
    b=budget if isinstance(budget,int) else len(ep);cens=min(len(cp),(2*b*nc+ne)//(2*ne)) if isinstance(budget,int) else len(cp)
    reasons=[];train=[];inner=[]
    if len(ep)<b:reasons.append('INSUFFICIENT_EVENTS')
    if not cens:reasons.append('NO_TRAIN_CENSORS')
    if not test or not e[test].sum() or e[test].sum()==len(test):reasons.append('TEST_EVENT_OR_CENSOR_SUPPORT')
    if len(ep)>=b and cens and b:
        train=sorted(ep[:b]+cp[:cens]);inner=stratified(train,e,3,seed('inner',scenario,label,rep,fold,budget))
    if len(train)<8:reasons.append('RELIABILITY_OUTER_N_LT8')
    if not inner or any(len(train)-len(v)<6 or not v or not e[v].sum() or not e[sorted(set(train)-set(v))].sum() for v in inner):reasons.append('INNER_RELIABILITY_OR_EVENT_SUPPORT')
    require(set(train)<=set(pool) and not set(train)&set(test) and not set(pool)&set(test),'HOLD_SYNTH_SPLIT')
    return dict(train=train,test=test,pool=pool,inner=inner,reasons=reasons)

def plans(profile):
    require(profile in ('SMOKE','BENCHMARK','FULL'),'HOLD_PROFILE')
    if profile=='SMOKE':
        specs=[('ALIGNED_RELIABLE_SIGNAL',1000,POPS[1],0,b) for b in (10,40)]
        panels={'SMOKE_48':48};dim=48;k=8
    elif profile=='BENCHMARK':
        specs=[(sc,1000,POPS[1],0,10) for sc in SCENARIOS]
        specs += [('ALIGNED_RELIABLE_SIGNAL',1000,POPS[1],0,b) for b in (20,'FULL_POOL')]
        specs.sort(key=lambda x:(SCENARIOS.index(x[0]),x[1],str(x[4])))
        panels=PANEL_SIZES;dim=15079;k=1000
    else:
        specs=[(sc,w,pop,fold,bud) for sc in SCENARIOS for w in range(10) for pop in POPS for fold in range(5) for bud in BUDGETS]
        panels=PANEL_SIZES;dim=15079;k=1000
    out=[]
    for sc,w,pop,fold,bud in specs:
        _,_,t,e,names,groups=world(sc,dim,w)
        alloc=allocation(groups,e,sc,w,fold,pop,bud)
        for panel,p in panels.items():
            task=dict(scenario=sc,pop=pop,panel=panel,p=p,dimension=dim,k=k,rep=w,world_id=w,fold=fold,budget=bud,**alloc)
            task['key']=json_hash(task)[:24];out.append(task)
    require(len(set(x['key'] for x in out))==len(out),'HOLD_TASK_KEY_COLLISION')
    return out

def cache_partitions(a,b,g,names,inner,config):
    parts=[];indices=np.arange(len(names))
    for val in list(inner)+[[]]:
        tr=np.array([i not in set(val) for i in indices]);nn=tuple(n for n,k in zip(names,tr) if k)
        try:rel=fit_reliability(a[tr],b[tr],nn,nn,g,nn,config);hold=None
        except Hold as ex:rel=None;hold=str(ex)
        parts.append((tr,nn,rel,hold))
    return parts

def arm_for(part,g,name):
    tr,nn,rel,hold=part
    if name=='STRUCTURAL_ALL':return Arm(tuple(range(len(g))),readonly(np.ones(len(g)))),json_hash({'structural_genes':g,'training_ids':nn,'no_reliability_fit':True})
    require(rel is not None,hold or 'HOLD_RELIABILITY_UNAVAILABLE')
    require(name in rel.arm_table,'HOLD_ARM_NOT_SUPPORTED');return rel.arm_table[name],rel.sha256

def transforms(mat,g,parts,name):
    result=[]
    for part in parts:
        tr,_,_,_=part;arm,rel=arm_for(part,g,name);tf=fit_transform(mat[tr],g,arm)
        result.append((tr,tf,tf.apply(mat,g),rel))
    return result

def fit_modality(parts,t,e):
    scores=np.zeros(len(LAMBDAS));diags=[]
    for tr,tf,z,rh in parts[:-1]:
        require(e[tr].sum()>0 and e[~tr].sum()>0,'HOLD_INNER_EVENT_SUPPORT')
        training=Breslow(z[tr],t[tr],e[tr]);full=Breslow(z,t,e);fd=[]
        for j,lam in enumerate(LAMBDAS):
            beta,d=training.fit_ridge(lam);scores[j]+=full.ell_grad(beta)[0]-training.ell_grad(beta)[0];fd.append(d)
        diags.append(fd)
    lam=_choose(scores);tr,tf,z,rh=parts[-1];beta,d=Breslow(z,t,e).fit_ridge(lam)
    return {'tf':tf,'z':z,'beta':beta,'lambda':lam,'scores':scores.tolist(),'diagnostics':diags+[d],'inner_receipts':[{'reliability_hash':v[3],'transform_hash':v[1].sha256} for v in parts[:-1]],'final_reliability_hash':rh}

def fit_try(parts,t,e):
    try:return fit_modality(parts,t,e),None
    except Hold as ex:return None,str(ex)

def grid(pool_t,pool_e):
    tau=H.train_tau(pool_t,pool_e);lo=float(np.quantile(pool_t,.1,method='linear'))
    return [] if tau is None or lo>=tau else np.linspace(lo,tau,P.POLICY['grid_points']).tolist()
def curve(t,e,tr,te,scale,times):
    if not times:return P.unavailable('NO_COMMON_GRID')
    gamma=scale['gamma']
    if gamma is None:return dict(P.unavailable('SCALE_UNAVAILABLE'),scale=scale)
    try:return dict(P.breslow_curve(t,e,gamma*tr,gamma*te,times),scale=scale)
    except Hold as ex:return {'status':'NOT_EVALUABLE','reason':str(ex),'scale':scale}
def ridge_scale(t,e,score):
    # Fixed lambda=1 per observed event on standardized score. Not a tuned policy.
    from scipy.optimize import brentq
    score=np.asarray(score,float);sd=float(score.std())
    if not math.isfinite(sd) or sd<=1e-12:return {'gamma':0.,'status':'BOUNDARY_ZERO_CONSTANT','lambda':1.}
    co=Breslow(((score-score.mean())/sd)[:,None],t,e)
    def g(b):return float(co.objective(np.array([b]),1.)[1][0])
    if g(0)>=0:return {'gamma':0.,'status':'BOUNDARY_ZERO','lambda':1.}
    hi=1.
    while g(hi)<0 and hi<1024:hi*=2
    require(g(hi)>=0,'HOLD_PENALIZED_SCALE_BRACKET')
    root=float(brentq(g,0.,hi,xtol=1e-12));require(abs(g(root))<=1e-7 and root>0,'HOLD_PENALIZED_SCALE_ROOT')
    return {'gamma':root/sd,'status':'FINITE_POSITIVE_RIDGE','lambda':1.}

def clipped_indices(times,pt,tt,bt):
    ts=np.asarray(times,float)
    return np.flatnonzero((ts>=tt.min())&(ts<tt.max())&(ts<pt.max())&(ts<=bt.max())&((tt[:,None]>ts[None,:]).sum(axis=0)>=2))

def compact_fit(m):
    return None if m is None else {'lambda':m['lambda'],'transform_sha256':m['tf'].sha256,'beta_sha256':array_hash(m['beta']),'scores':m['scores'],'diagnostics':m['diagnostics'],'inner_receipts':m['inner_receipts'],'final_reliability_hash':m['final_reliability_hash']}

def predict_arm(src,tgt,target_x,g,t,e,gate_seed,times,src_error,tgt_error):
    out={'status':'HOLD' if src is None or tgt is None else 'PREDICTIONS_CAPTURED','source_error':src_error,'target_error':tgt_error,'source_model':compact_fit(src),'target_model':compact_fit(tgt),'gate':None,'predictions':{},'apparent':{},'curves':{},'ridge_scale_curves':{}}
    if tgt is None:return out
    z=tgt['tf'].apply(target_x,g);zt=tgt['z'];target=_score(z,tgt['beta']);app=_score(zt,tgt['beta'])
    pred={'TARGET_TRAINED':target};ap={'TARGET_TRAINED':app};curves={'TARGET_TRAINED':curve(t,e,app,target,{'gamma':1.,'status':'TARGET_LP'},times)}
    ridge_curves={'TARGET_TRAINED':curves['TARGET_TRAINED']}
    if src is not None:
        # Exact original transfer uses target training standardized coordinate.
        require(src['tf'].arm.sha256==tgt['tf'].arm.sha256,'HOLD_ARM_COORDINATE_MISMATCH')
        raw=_score(z,src['beta']);raw_a=_score(zt,src['beta']);gate=confidence_gate(t,e,raw_a,gate_seed)
        sign=1 if gate['forced']=='POS' else -1;fo=sign*raw;fa=sign*raw_a
        pred.update(RAW_SOURCE=raw,NEG_SOURCE=-raw,FORCED_SIGN=fo,GATED=target.copy() if gate['action']=='M0' else fo.copy())
        ap.update(RAW_SOURCE=raw_a,NEG_SOURCE=-raw_a,FORCED_SIGN=fa,GATED=app.copy() if gate['action']=='M0' else fa.copy())
        for k in ('RAW_SOURCE','NEG_SOURCE'):
            try:sc=fit_nonnegative_scale(t,e,ap[k])
            except Hold as ex:sc={'gamma':None,'status':'NOT_EVALUABLE','reason':str(ex)}
            curves[k]=curve(t,e,ap[k],pred[k],sc,times)
            try:rc=ridge_scale(t,e,ap[k]);ridge_curves[k]=curve(t,e,ap[k],pred[k],rc,times)
            except Hold as ex:ridge_curves[k]=P.unavailable(str(ex))
        curves['FORCED_SIGN']=curves['RAW_SOURCE' if sign==1 else 'NEG_SOURCE'];curves['GATED']=curves['TARGET_TRAINED' if gate['action']=='M0' else 'FORCED_SIGN'];out['gate']=gate
        ridge_curves['FORCED_SIGN']=ridge_curves['RAW_SOURCE' if sign==1 else 'NEG_SOURCE'];ridge_curves['GATED']=ridge_curves['TARGET_TRAINED' if gate['action']=='M0' else 'FORCED_SIGN']
    out['ridge_scale_curves']=ridge_curves
    out['predictions']={k:v.tolist() for k,v in pred.items()};out['apparent']={k:v.tolist() for k,v in ap.items()};out['curves']=curves
    return out

def fit_task(task):
    start=time.monotonic()
    if task['reasons']:return {'key':task['key'],'status':'NOT_EVALUABLE_BUDGET','reasons':task['reasons'],'rows':[],'seconds':0.}
    a,b,t,e,names,_=world(task['scenario'],task['dimension'],task['world_id']);tr=task['train'];te=task['test'];pool=task['pool'];p=task['p']
    # Only train rows and train labels reach any fit. Test expression of target is
    # used solely for scoring; pool outcomes only define predeclared metric grid.
    x,y=a[tr,:p],b[tr,:p];tt,ee=t[tr],e[tr];g=tuple('G%05d'%j for j in range(p));n=tuple(names[i] for i in tr)
    inner=[[tr.index(i) for i in v] for v in task['inner']]
    conf=Config(k=task['k'],controls=20,root=seed('controls',task['key']))
    parts=cache_partitions(x,y,g,n,inner,conf)
    times=grid(t[pool],e[pool]);rows=[];weighted=None
    for arm in ARMS:
        mods={};errors={};trs={}
        for lab,mat in [('ARRAY',x),('RNA',y)]:
            try:trs[lab]=transforms(mat,g,parts,arm);mods[lab],errors[lab]=fit_try(trs[lab],tt,ee)
            except Hold as ex:mods[lab]=None;errors[lab]=str(ex)
        for direction,s,l,mat in [('ARRAY_TO_RNA','ARRAY','RNA',b),('RNA_TO_ARRAY','RNA','ARRAY',a)]:
            try:r=predict_arm(mods[s],mods[l],mat[te,:p],g,tt,ee,seed('gate',task['key'],arm,direction),times,errors[s],errors[l])
            except Hold as ex:r={'status':'HOLD','source_error':str(ex),'target_error':None,'gate':None,'predictions':{},'apparent':{},'curves':{},'ridge_scale_curves':{}}
            rows.append(dict(direction=direction,arm=arm,null_index=None,**r))
        if arm=='WEIGHTED':weighted=mods,errors,trs
    mods,errors,trs=weighted
    for j in range(20):
        # Exact R01 permuted source outcomes rule: target vector and model stay fixed.
        perm=np.random.Generator(np.random.PCG64(derived_seed(conf.root,'null_source',j))).permutation(len(n))
        for direction,s,l,mat in [('ARRAY_TO_RNA','ARRAY','RNA',b),('RNA_TO_ARRAY','RNA','ARRAY',a)]:
            source,err=fit_try(trs[s],tt[perm],ee[perm]) if s in trs else (None,errors[s])
            try:r=predict_arm(source,mods[l],mat[te,:p],g,tt,ee,seed('gate',task['key'],'WEIGHTED',direction,'NULL',j),times,err,errors[l])
            except Hold as ex:r={'status':'HOLD','source_error':str(ex),'target_error':None,'gate':None,'predictions':{},'apparent':{},'curves':{},'ridge_scale_curves':{}}
            orig=next(v for v in rows if v['arm']=='WEIGHTED' and v['direction']==direction and v['null_index'] is None)
            if 'TARGET_TRAINED' in r['predictions']:
                require(r['predictions']['TARGET_TRAINED']==orig['predictions'].get('TARGET_TRAINED'),'HOLD_NULL_TARGET_CHANGED')
            rows.append(dict(direction=direction,arm='WEIGHTED',null_index=j,**r))
    require(len(rows)==130,'HOLD_EXPECTED_ROWS')
    # Retain realized matched random overlap and weight movement from outer permitted records.
    rel=parts[-1][2];control={}
    if rel:
        top=set(rel.arm_table['TOP'].indices) if 'TOP' in rel.arm_table else set()
        for name,arm in rel.arm_table.items():
            if name.startswith('RANDOM_'):control[name]={'overlap_with_TOP':len(top&set(arm.indices))}
            if name.startswith('SHUFFLE_'):control[name]={'weights_moved':int(np.count_nonzero(arm.weights!=rel.arm_table['WEIGHTED'].weights))}
    return {'key':task['key'],'status':'FIT_BLOCK_COMPLETE','rows':rows,'times':times,'control_realization':control,'train_ids':n,'test_ids':[names[i] for i in te],'train_event_count':int(ee.sum()),
            'train_outcome_hash':json_hash({'t':array_hash(tt),'e':array_hash(ee)}),'seconds':time.monotonic()-start}

def support_values(s,rt,re,tt,ee,pred):
    sr=E.support_report(s);out={k:None for k in METRIC_METHODS}
    if s.status!='PASS':return {'support':sr,'uno':out}
    if sr['pairs']<POLICY['min_pairs'] or sr['distinct_earlier_events']<POLICY['min_events']:
        sr['status']='INSUFFICIENT_PREFIT_SUPPORT';return {'support':sr,'uno':out}
    official,Surv=E.official_api();a,b=Surv.from_arrays(np.asarray(re,bool),rt),Surv.from_arrays(np.asarray(ee,bool),tt)
    for k,v in pred.items():
        v=np.asarray(v,float);local=H.uno_on_support(s,v);c=float(official(a,b,v,tau=s.tau,tied_tol=H.TOL)[0]);require(math.isfinite(c) and abs(c-local)<=1e-12,'HOLD_UNO_REFERENCE_MISMATCH');out[k]=c
    if out['RAW_SOURCE'] is not None:require(abs(out['RAW_SOURCE']+out['NEG_SOURCE']-1)<=1e-12,'HOLD_SIGN_SYMMETRY')
    return {'support':sr,'uno':out}
def evaluate_task(task,fit):
    if fit['status']=='NOT_EVALUABLE_BUDGET':return {'key':task['key'],'status':'NOT_EVALUABLE_BUDGET','rows':[]}
    _,_,t,e,names,groups=world(task['scenario'],task['dimension'],task['world_id']);tr=task['train'];te=task['test'];pool=task['pool'];pop=list(groups[task['pop']])
    require(fit['test_ids']==[names[i] for i in te] and fit['train_ids']==[names[i] for i in tr],'HOLD_EVAL_IDS')
    pt,pe=t[pool],e[pool];tt,ee=t[te],e[te];bt,be=t[tr],e[tr]
    require(fit['train_outcome_hash']==json_hash({'t':array_hash(bt),'e':array_hash(be)}),'HOLD_TRAIN_OUTCOME_HASH')
    require(fit['times']==grid(pt,pe),'HOLD_GRID_REPLAY')
    s=H.evaluation_support(pt,pe,tt,ee);sens=E.same_tau_support(s,t[pop],e[pop],tt);bud=E.same_tau_support(s,bt,be,tt)
    rows=[]
    ix=clipped_indices(fit['times'],pt,tt,bt);ct=np.asarray(fit['times'])[ix]
    csp=P.local_brier(pt,pe,tt,ee,ct,np.full((len(tt),len(ct)),.5)) if len(ct)>=2 else P.unavailable('FEWER_THAN_TWO_SUPPORTED_LOCKED_POINTS')
    def secondary(cur):
        if cur['status']!='CAPTURED':return {**P.unavailable(cur['reason']),'ibs':None}
        if csp['status']!='EVALUABLE_LOCAL_ONLY':return {**P.unavailable(csp['reason']),'ibs':None}
        prob=P.reconstruct(cur,len(te),len(fit['times']))
        b=P.reference_brier(pt,pe,tt,ee,ct,prob[:,ix])
        return {x:b.get(x) for x in ('status','reason','ibs','reference_version')}
    for r in fit['rows']:
        item={k:r[k] for k in ('direction','arm','null_index','status','gate')}
        item['uno_primary']=support_values(s,pt,pe,tt,ee,r['predictions'])
        item['uno_full_sensitivity']=support_values(sens,t[pop],e[pop],tt,ee,r['predictions'])
        item['uno_budget_sensitivity']=support_values(bud,bt,be,tt,ee,r['predictions'])
        item['apparent_strict_C']={k:__import__('p6_clinical_models').strict_train_c(bt,be,v)[0] for k,v in r['apparent'].items()}
        item['ibs']={};item['calibration_slope']={}
        for k,cur in r['curves'].items():
            if cur['status']=='CAPTURED':
                prob=P.reconstruct(cur,len(te),len(fit['times']))
                bv=P.reference_brier(pt,pe,tt,ee,fit['times'],prob)
                item['ibs'][k]={x:bv.get(x) for x in ('status','reason','ibs','reference_version')}
                tau=s.tau;gamma=cur['scale']['gamma']
                if tau is not None and gamma is not None and gamma>0 and np.count_nonzero(ee.astype(bool)&(tt<tau))>=POLICY['calibration_min_events']:
                    item['calibration_slope'][k]=calibration_slope(np.minimum(tt,tau),ee.astype(bool)&(tt<tau),gamma*np.asarray(r['predictions'][k]),scale_kind='LOG_RELATIVE_HAZARD')
                else:item['calibration_slope'][k]={'status':'NOT_EVALUABLE','reason':'INSUFFICIENT_EVENTS_OR_SCALE'}
            else:item['ibs'][k]={'status':cur['status'],'reason':cur['reason'],'ibs':None}
        item['ibs_clipped']={k:secondary(cur) for k,cur in r['curves'].items()}
        item['ibs_ridge_scale_clipped']={k:secondary(cur) for k,cur in r['ridge_scale_curves'].items()}
        rows.append(item)
    return {'key':task['key'],'status':'EVAL_BLOCK_COMPLETE','rows':rows,'ibs_support':{'original_points':len(fit['times']),'clipped_points':len(ct),'clipped_range':[float(ct[0]),float(ct[-1])] if len(ct) else [],'status':csp['status'],'reason':csp.get('reason')}}

def validate_fit(task,p):
    require(p['key']==task['key'],'HOLD_FIT_KEY')
    if task['reasons']:require(p['status']=='NOT_EVALUABLE_BUDGET' and p['reasons']==task['reasons'] and p['rows']==[],'HOLD_UNSUPPORTED_BLOCK');return
    require(p['status']=='FIT_BLOCK_COMPLETE' and len(p['rows'])==130,'HOLD_FIT_BLOCK')
    roster={(r['direction'],r['arm'],r['null_index']) for r in p['rows']}
    expected={(d,a,None) for d in DIRECTIONS for a in ARMS}|{(d,'WEIGHTED',j) for d in DIRECTIONS for j in range(20)}
    require(roster==expected,'HOLD_FIT_ROW_ROSTER')
    for r in p['rows']:
        pred=r['predictions'];require(set(pred)<=set(METRIC_METHODS),'HOLD_METHOD_ROSTER')
        for v in pred.values():require(len(v)==len(task['test']) and np.isfinite(v).all(),'HOLD_PREDICTION_ARRAY')
        if r['gate'] is not None:
            require(set(pred)==set(METRIC_METHODS),'HOLD_GATE_METHODS')
            k='TARGET_TRAINED' if r['gate']['action']=='M0' else 'FORCED_SIGN'
            require(pred['GATED']==pred[k],'HOLD_GATE_FALLBACK')
def validate_eval(task,p):
    require(p['key']==task['key'],'HOLD_EVAL_KEY')
    require((p['status']=='NOT_EVALUABLE_BUDGET' and task['reasons'] and not p['rows']) or (p['status']=='EVAL_BLOCK_COMPLETE' and not task['reasons'] and len(p['rows'])==130),'HOLD_EVAL_BLOCK')

def report_for(plan,fitfiles,evalfiles,binding,fit_lock,evbind):
    summary={'fit_blocks':len(fitfiles),'expected_blocks':len(plan),'eval_blocks':len(evalfiles),'fit_complete':len(fitfiles)==len(plan),'eval_complete':len(evalfiles)==len(plan),'budget_support':{},'fit_diagnostics':{},'evaluation':{},'control_contrasts':{},'partial_metrics_not_aggregated':len(evalfiles)!=len(plan),'world_diagnostics':{},'block_timing':[]}
    by=collections.defaultdict(list);pmap={x['key']:x for x in plan}
    for t in plan:by[(t['scenario'],t['pop'],t['panel'],str(t['budget']))].append(t)
    for k,ts in by.items():summary['budget_support']['|'.join(k)]={'planned':len(ts),'necessary_support':sum(not t['reasons'] for t in ts)}
    counts=collections.Counter();reasons=collections.Counter();secs=[]
    for k,p in fitfiles.items():
        b=receipt(p,binding,k);validate_fit(pmap[k],b);secs.append(b['seconds']);summary['block_timing'].append({'task_key':k,'scenario':pmap[k]['scenario'],'world_id':pmap[k]['world_id'],'pop':pmap[k]['pop'],'panel':pmap[k]['panel'],'budget':pmap[k]['budget'],'seconds':b['seconds'],'fit_status':b['status']})
        for r in b['rows']:
            counts[r['status']]+=1
            if r['status']=='HOLD':
                for x in (r.get('source_error'),r.get('target_error')):
                    if x:reasons[x.split(':')[0]]+=1
    summary['fit_diagnostics']={'row_status_counts':dict(counts),'hold_reason_counts':dict(reasons),'fit_wall_seconds_sum':sum(secs)}
    if len(evalfiles)!=len(plan):return summary
    aggregates=collections.defaultdict(list); contrasts=collections.defaultdict(list); worlds=collections.defaultdict(list)
    comparison={'TOP_MINUS_RANDOM_MEAN':('TOP',tuple('RANDOM_%02d'%i for i in range(1,21))),
                'TOP_MINUS_BOTTOM':('TOP',('BOTTOM',)),
                'WEIGHTED_MINUS_EQUAL':('WEIGHTED',('PAIRED_VARIABLE_ALL',)),
                'WEIGHTED_MINUS_SHUFFLE_MEAN':('WEIGHTED',tuple('SHUFFLE_%02d'%i for i in range(1,21)))}
    for k,p in evalfiles.items():
        t=pmap[k];block=receipt(p,evbind,k);validate_eval(t,block)
        lookup={(r['direction'],r['arm'],r['null_index']):r for r in block['rows']}
        for d in DIRECTIONS:
            for method in ('TARGET_TRAINED','GATED','RAW_SOURCE'):
                def metric(arm,j=None):
                    a=lookup.get((d,arm,j));return a['uno_primary']['uno'][method] if a else None
                for label,(arm,family) in comparison.items():
                    x=metric(arm);y=[metric(a) for a in family]
                    key=(t['scenario'],t['pop'],t['panel'],str(t['budget']),d,method,label)
                    contrasts[key].append(float(x-np.mean(y)) if x is not None and all(v is not None for v in y) else None)
                x=metric('WEIGHTED');y=[metric('WEIGHTED',j) for j in range(20)]
                key=(t['scenario'],t['pop'],t['panel'],str(t['budget']),d,method,'WEIGHTED_MINUS_OUTCOME_NULL_MEAN')
                contrasts[key].append(float(x-np.mean(y)) if x is not None and all(v is not None for v in y) else None)
        for r in block['rows']:
            key=(t['scenario'],t['pop'],t['panel'],str(t['budget']),r['direction'],r['arm'],str(r['null_index']))
            u=r['uno_primary']['uno'];ref=lookup.get((r['direction'],'STRUCTURAL_ALL',None));baseline=ref['uno_primary']['uno']['TARGET_TRAINED'] if ref else None
            aggregates[key].append((r,u,baseline))
            if r['null_index'] is None:worlds[(t['scenario'],t['world_id'],t['pop'],t['panel'],str(t['budget']),r['direction'],r['arm'])].append((r,u))
    for key,rr in aggregates.items():
        # Gate conditional and joint harm distinguish denominators; missing metrics not interpreted as zero.
        paired=[(r,u['GATED']-u['TARGET_TRAINED']) for r,u,_ in rr if u['GATED'] is not None and u['TARGET_TRAINED'] is not None and r['gate'] is not None]
        allowed=[d for r,d in paired if r['gate']['action']!='M0'];total=[u['GATED']-b for r,u,b in rr if u['GATED'] is not None and b is not None]
        allgate=[r['gate'] for r,_,_ in rr if r['gate'] is not None]
        n=len(rr);joint=sum(d< -1e-12 for d in allowed)
        summary['evaluation']['|'.join(key)]={'rows':n,'gate_available':len(allgate),'gate_allowed':sum(g['action']!='M0' for g in allgate),'paired_uno_rows':len(paired),'conditional_harm_denominator':len(allowed),'conditional_harm_count':joint,'joint_harm_denominator':len(paired),'joint_harm_count':joint,'mean_delta_gated_vs_matched_target':float(np.mean([d for _,d in paired])) if paired else None,'mean_delta_gated_vs_structural_target':float(np.mean(total)) if total else None,'total_utility_denominator':len(total),'ibs_available_rows':sum(r['ibs'].get('GATED',{}).get('status')=='EVALUABLE_REFERENCE_VERIFIED' for r,_,_ in rr),'ibs_clipped_available_rows':sum(r['ibs_clipped'].get('GATED',{}).get('status')=='EVALUABLE_REFERENCE_VERIFIED' for r,_,_ in rr),'ibs_ridge_scale_clipped_available_rows':sum(r['ibs_ridge_scale_clipped'].get('GATED',{}).get('status')=='EVALUABLE_REFERENCE_VERIFIED' for r,_,_ in rr)}
    for key,rr in worlds.items():
        vals=[u['GATED']-u['TARGET_TRAINED'] for r,u in rr if u['GATED'] is not None and u['TARGET_TRAINED'] is not None]
        summary['world_diagnostics']['|'.join(map(str,key))]={'scheduled_supported_rows':len(rr),'paired_rows':len(vals),'mean_delta_within_world':float(np.mean(vals)) if vals else None,'gate_allowed':sum(r['gate'] is not None and r['gate']['action']!='M0' for r,u in rr)}
    for key,values in contrasts.items():
        yes=[v for v in values if v is not None]
        summary['control_contrasts']['|'.join(key)]={'planned_blocks':len(values),'paired_complete_family_blocks':len(yes),'missing_blocks':len(values)-len(yes),'mean_paired_delta':float(np.mean(yes)) if yes else None}
    return summary

def run(a):
    code=code_binding();env=environment();plan=plans(a.profile);out=a.output or pathlib.Path.home()/'P6_RELIABILITY_SYNTHETIC_RUNS'/f'{PREFIX}_{a.profile}'
    out.mkdir(parents=True,exist_ok=True)
    with (out/'RUN_LOCK').open('a') as lf:
        fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest={'profile':a.profile,'synthetic_only':True,'clinical_authorization':False,'policy':POLICY,'code':code,'fit_environment':env,'plan_sha256':json_hash(plan),'r04':read(HERE/'R04_AGGREGATE_BINDING.json')}
        confirm_or_write(out/'MANIFEST.json',manifest);confirm_or_write(out/'TASK_PLAN.json',plan);binding=json_hash(manifest)
        pmap={t['key']:t for t in plan};fp=out/'FIT';ep=out/'EVAL';fp.mkdir(exist_ok=True);ep.mkdir(exist_ok=True)
        def scan(folder,bind,valid):
            found={}
            for p in sorted(folder.glob('*.json')):
                k=p.stem;require(k in pmap,'HOLD_UNKNOWN_CHECKPOINT');v=receipt(p,bind,k);valid(pmap[k],v);found[k]=p
            return found
        ff=scan(fp,binding,validate_fit)
        if (out/'PREDICTION_LOCK.json').exists():require(len(ff)==len(plan),'HOLD_MISSING_LOCKED_FIT_CHECKPOINT')
        if a.stage in ('fit','all') and not (out/'PREDICTION_LOCK.json').exists():
            todo=[t for t in plan if t['key'] not in ff]
            if a.max_new is not None:todo=todo[:a.max_new]
            def save(t,v):
                validate_fit(t,v);p=fp/(t['key']+'.json');write_receipt(p,binding,t['key'],v);ff[t['key']]=p;print('FIT',len(ff),'/',len(plan),t['pop'],t['budget'],v['status'],flush=True)
            if a.workers==1:
                for t in todo:save(t,fit_task(t))
            else:
                # Bounded in-flight queue; completed checkpoint never redone on resume.
                with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as ex:
                    itr=iter(todo);pending={}
                    for _ in range(a.workers):
                        t=next(itr,None)
                        if t is not None:pending[ex.submit(fit_task,t)]=t
                    while pending:
                        done,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
                        for fut in done:
                            t=pending.pop(fut);save(t,fut.result());n=next(itr,None)
                            if n is not None:pending[ex.submit(fit_task,n)]=n
        lock=None;ef={};evbind=None;status='PARTIAL_FIT'
        if len(ff)==len(plan):
            lock={'binding':binding,'fit_receipts':{k:sha(p) for k,p in sorted(ff.items())},'plan_sha256':json_hash(plan),'clinical_authorization':False}
            confirm_or_write(out/'PREDICTION_LOCK.json',lock);status='PREDICTIONS_LOCKED'
            if a.stage in ('all','eval'):
                try:E.official_api()
                except Hold as ex:status=str(ex)
                else:
                    em={'prediction_lock_sha256':sha(out/'PREDICTION_LOCK.json'),'reference':md.version('scikit-survival'),'sklearn':md.version('scikit-learn'),'environment':env}
                    confirm_or_write(out/'EVAL_MANIFEST.json',em);evbind=json_hash(em);ef=scan(ep,evbind,validate_eval)
                    todo=[t for t in plan if t['key'] not in ef]
                    if a.max_new is not None:todo=todo[:a.max_new]
                    for t in todo:
                        v=evaluate_task(t,receipt(ff[t['key']],binding,t['key']));validate_eval(t,v);p=ep/(t['key']+'.json');write_receipt(p,evbind,t['key'],v);ef[t['key']]=p
                        print('EVAL',len(ef),'/',len(plan),flush=True)
                    status='PASS_SYNTHETIC_TECHNICAL_RUNNER' if len(ef)==len(plan) else 'PARTIAL_EVALUATION'
            elif (out/'EVAL_MANIFEST.json').is_file():
                em=read(out/'EVAL_MANIFEST.json');require(em['prediction_lock_sha256']==sha(out/'PREDICTION_LOCK.json'),'HOLD_EVAL_LOCK');evbind=json_hash(em);ef=scan(ep,evbind,validate_eval)
                status='PASS_SYNTHETIC_TECHNICAL_RUNNER' if len(ef)==len(plan) else 'PARTIAL_EVALUATION'
        s=report_for(plan,ff,ef,binding,lock,evbind);s.update(status=status,profile=a.profile,synthetic_only=True,clinical_authorization=False,binding=binding,policy=POLICY,meta_note='No clinical rows. World is independent unit; 5 folds within world depend. Technical feasibility only. R02 and ridge-scale IBS are descriptive.')
        # Each review is immutable and collision-safe; exclude detailed synthetic fit checkpoints.
        rd=pathlib.Path(tempfile.mkdtemp(prefix=f'{PREFIX}_{a.profile}_',dir=out));publish(rd/'SUMMARY.json',s)
        z=rd/(rd.name+'_review.zip')
        with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as f:
            for n in ('SUMMARY.json',):f.write(rd/n,n)
            for n in ('MANIFEST.json','PREDICTION_LOCK.json','EVAL_MANIFEST.json'):
                if (out/n).is_file():f.write(out/n,n)
        print('STATUS:',status);print('REVIEW_ZIP:',z)
    return 0

def parity_test():
    # Cached modality implementation vs unmodified R01 on identical fixture.
    from test_reliability_candidate import fixture
    from p6_clinical_core import strata_folds
    a,b,g,n,t,e=fixture();x,y=a[:30],b[:30];nn=n[:30];tt=t[:30];ee=e[:30]
    c=Config(k=8,controls=20);folds=strata_folds(nn,ee,3,681590);inner=[[nn.index(v) for v in q] for q in folds]
    parts=cache_partitions(x,y,g,nn,inner,c)
    for arm in ('STRUCTURAL_ALL','TOP','WEIGHTED','RANDOM_01','SHUFFLE_01'):
        fa=fit_modality(transforms(x,g,parts,arm),tt,ee);fb=fit_modality(transforms(y,g,parts,arm),tt,ee)
        f=fit_arm(x,y,nn,nn,tt,ee,g,nn,folds,arm,'ARRAY_TO_RNA',c)
        require(fa['lambda']==f.lambda_source and fb['lambda']==f.lambda_target,'HOLD_PARITY_LAMBDA')
        np.testing.assert_array_equal(fa['beta'],f.beta_source);np.testing.assert_array_equal(fb['beta'],f.beta_target)
        require(fa['tf'].sha256==f.source_transform.sha256 and fb['tf'].sha256==f.target_transform.sha256,'HOLD_PARITY_TRANSFORM')
        print('PARITY PASS',arm,flush=True)
    require(len(plans('SMOKE'))==2 and len(plans('BENCHMARK'))==12,'HOLD_PROFILE_ROSTER')
    a,b,t,e,n,g=world('ALIGNED_RELIABLE_SIGNAL',48,0);aa,bb,tt,ee,nn,gg=world('ALIGNED_RELIABLE_SIGNAL',48,1)
    require(not np.array_equal(a,aa) and not np.array_equal(t,tt) and not set(n)&set(nn),'HOLD_WORLD_INDEPENDENCE')
    x=ridge_scale(np.array([1.,2.,3.,4.,5.]),np.array([1,1,1,1,0]),np.array([5.,4.,3.,2.,1.]))
    require(x['status']=='FINITE_POSITIVE_RIDGE' and x['gamma']>0,'HOLD_SCALE_SEPARATION_TEST')
    require(ridge_scale(np.arange(1.,6.),np.array([1,1,1,1,0]),np.arange(1.,6.))['gamma']==0,'HOLD_SCALE_BOUNDARY_TEST')
    require(clipped_indices([1,2,3,4,5,6],np.array([1,5]),np.array([2,5,6]),np.array([1,4])).tolist()==[1,2,3],'HOLD_CLIPPED_GRID_TEST')
    print('HISTORICAL_ANALYTIC_FIXTURES',H.metric_fixture_tests(False))
    try:E.official_api()
    except Hold as ex:print('REFERENCE_FIXTURES',str(ex))
    else:print('HISTORICAL_REFERENCE_FIXTURES',H.metric_fixture_tests(True))
    print('SELF_TEST PASS')
def preflight(a):
    code=code_binding();plan=plans(a.profile);counts=collections.defaultdict(collections.Counter);worlds={};windows=collections.Counter()
    for task in plan:
        sc,w,pop,panel,bud=task['scenario'],task['world_id'],task['pop'],task['panel'],task['budget']
        _,_,t,e,n,g=world(sc,task['dimension'],w)
        worlds[(sc,w)]={'outcome_sha256':json_hash({'t':array_hash(t),'e':array_hash(e)}),'subgroups':{k:[len(v),int(e[list(v)].sum())] for k,v in g.items()}}
        c=counts[(sc,pop,panel,str(bud))];c['planned']+=1
        if task['reasons']:
            for reason in task['reasons']:c[reason]+=1
            continue
        c['necessary_support']+=1;pt,pe=t[task['pool']],e[task['pool']];tt,ee=t[task['test']],e[task['test']];bt=t[task['train']]
        h=H.evaluation_support(pt,pe,tt,ee);sr=E.support_report(h)
        if h.status=='PASS' and sr['pairs']>=POLICY['min_pairs'] and sr['distinct_earlier_events']>=POLICY['min_events']:c['uno_geometry_supported']+=1
        times=grid(pt,pe)
        if times and times[-1]<=bt.max():
            p=np.full((len(tt),len(times)),.5);original=P.local_brier(pt,pe,tt,ee,times,p)
            if original['status']=='EVALUABLE_LOCAL_ONLY':c['fixed_ibs_geometry_supported']+=1
            ci=clipped_indices(times,pt,tt,bt);ct=np.asarray(times)[ci]
            if len(ct)>=2:
                clipped=P.local_brier(pt,pe,tt,ee,ct,p[:,ci])
                if clipped['status']=='EVALUABLE_LOCAL_ONLY':c['clipped_ibs_geometry_supported']+=1
        else:c['fixed_grid_capture_unavailable']+=1
    require(len({v['outcome_sha256'] for v in worlds.values()})==len(worlds),'HOLD_DUPLICATE_WORLD')
    out=a.output or pathlib.Path.home()/'P6_RELIABILITY_SYNTHETIC_RUNS'/f'{PREFIX}_{a.profile}_PLAN'
    out.mkdir(parents=True,exist_ok=True);rd=pathlib.Path(tempfile.mkdtemp(prefix=f'{PREFIX}_{a.profile}_PLAN_',dir=out))
    totals=collections.Counter()
    for c in counts.values():totals.update(c)
    summary={'status':'PASS_PLAN_ONLY_NO_FITS','profile':a.profile,'policy':POLICY,'code':code,'plan_sha256':json_hash(plan),'world_count':len(worlds),'worlds':{'|'.join(map(str,k)):v for k,v in worlds.items()},'totals':dict(totals),'cells':{'|'.join(k):dict(v) for k,v in counts.items()},'clinical_authorization':False}
    publish(rd/'SUMMARY.json',summary);z=rd/(rd.name+'_review.zip')
    with zipfile.ZipFile(z,'x',zipfile.ZIP_DEFLATED) as f:f.write(rd/'SUMMARY.json','SUMMARY.json')
    print('TOTALS:',dict(totals));print('WORLD_COUNT:',len(worlds));print('REVIEW_ZIP:',z);return 0

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--profile',choices=('SMOKE','BENCHMARK','FULL'),default='SMOKE');ap.add_argument('--stage',choices=('fit','eval','all'),default='all');ap.add_argument('--output',type=pathlib.Path);ap.add_argument('--workers',type=int,default=1);ap.add_argument('--max-new',type=int);ap.add_argument('--self-test',action='store_true');ap.add_argument('--plan-only',action='store_true');ap.add_argument('--authorize-full',action='store_true');a=ap.parse_args()
    require(a.workers>=1 and (a.max_new is None or a.max_new>=1),'HOLD_RUN_ARGS')
    if a.self_test:code_binding();parity_test();return 0
    if a.plan_only:return preflight(a)
    require(a.profile!='FULL' or a.authorize_full,'HOLD_FULL_REQUIRES_EXPLICIT_AUTHORIZATION')
    return run(a)
if __name__=='__main__':sys.exit(main())
