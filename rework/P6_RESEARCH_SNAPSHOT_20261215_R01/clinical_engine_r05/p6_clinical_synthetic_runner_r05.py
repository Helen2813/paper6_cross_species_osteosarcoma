#!/usr/bin/env python3
"""Synthetic-only R06 rehearsal. No clinical inputs or historical simulation writes.
Screen exercises actual source MLP, fold-local Hallmark and confidence gate over
50 folds at 10/40 events, with support geometry (not final P3). Rank pilot
exercises actual fits, 6 predictions, ensemble/null and immutable prediction lock.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
import argparse,csv,platform,sys,time,itertools,json
from pathlib import Path
import numpy as np
import torch
import p6_clinical_core as c
import p6_clinical_models as m
import p6_clinical_candidate_workflow as w
import p6_clinical_prediction_lock_candidate as lock
import p6_clinical_eval_candidate as ev
import P6_06B_SIM_EVAL_CONTRACT_r01 as hist

# r06 §2 aggregate planning counts, NOT final patient rosters.
COUNTS=(('PAN1','PAN',265,160),('PAN2','PAN',130,93),('PAN3','PAN',144,75),('PAN4','PAN',123,83),('OV1','OV',127,72),('OV2','OV',185,129),('OV3','OV',258,120),('OV4','OV',221,109),('OV5','OV',438,244))
REGIMES=('R0','R2','R4','R5'); ROOT=52026121522017
POLICY={'screen_budgets':[10,40],'regimes':list(REGIMES),'outer_reps':10,'outer_folds':5,'minimum_authorizations':10,'minimum_complete_repetitions':8,'candidate_support_min_pairs':10,'candidate_support_min_events':2,'candidate_calibration_min_events':10,'gene_noise_sd':.35,'source_effect_magnitude':[.2,.45],'source_causal_modules':10,'covariance_within_block':.3,'covariance_between_blocks':.03,'baseline_hazard':.01,'pilot_regime':'R2','pilot_rep':0,'pilot_fold':0,'pilot_null_target':'PAN1','pilot_null_source':'PAN2','pilot_null_budget':10,'synthetic_only':True,'seed_root':ROOT}
# Separate target-centred worlds: all sources in one world have the same true
# source direction, permitting R5 opposite to target. NOT a coherent clinical
# network; worlds are not independent clinical replications.
def rng(*x):return np.random.default_rng(c.derived_seed(ROOT,*x))
def write(p,x):lock.write_new(Path(p),x)
def spec():
    genes=tuple(f'G{i:04d}' for i in range(500)); order=tuple(f'HALLMARK_SYN_{i:02d}' for i in range(50)); gmt=''.join('\t'.join([p,'SYNTHETIC',*genes[i*10:i*10+10]])+'\n' for i,p in enumerate(order)).encode();return c.make_hallmark_spec(gmt,c.digest(gmt),order,genes)
def truth(target):
    r=rng(target,'truth'); causal=r.choice(50,10,replace=False); bs=np.zeros(50); bs[causal]=r.uniform(.2,.45,10)*r.choice([-1,1],10);return bs,causal
def target_beta(target,regime,bs,causal):
    r=rng(target,regime,'target_truth'); frac,center,flip={'R0':(1,.9,0),'R2':(.5,.5,.1),'R4':(0,0,.5),'R5':(0,-.5,1)}[regime]; trans=r.choice(50,int(frac*50),replace=False);yes=np.intersect1d(causal,trans);no=np.setdiff1d(causal,trans);beta=np.zeros(50);beta[yes]=bs[yes]*np.maximum(r.normal(max(center,.05),.1,len(yes)),.05); rev=r.choice(no,round(flip*len(no)),replace=False);beta[rev]=-bs[rev]*np.maximum(r.normal(1,.1,len(rev)),.05);return beta
def make_data(target,desc,beta,role):
    name,disease,n,E=desc;r=rng(target,name,role,'data');cov=np.full((50,50),.03)
    for i in range(5):cov[i*10:i*10+10,i*10:i*10+10]=.3
    np.fill_diagonal(cov,1.);z=r.normal(size=(n,50))@np.linalg.cholesky(cov).T;x=np.repeat(z,10,axis=1)+r.normal(0,.35,(n,500));T=-np.log(np.clip(r.uniform(size=n),1e-12,1-1e-12))/(.01*np.exp(np.clip(z@beta,-8,8)));C=np.maximum(r.exponential(size=n),1e-12);q=np.sort(T/C);scale=(q[E-1]+q[E])/2;t=np.minimum(T,scale*C);e=(T<=scale*C).astype(int);c.require(int(e.sum())==E,'SYNTHETIC_EVENT_COUNT')
    ids=tuple(f'SYN_{target}_{name}_{i:04d}' for i in range(n));identities=tuple(c.Identity(i,i+'_SPEC',i+'_LINK') for i in ids);eligible=tuple(c.EligiblePatient(i,j,int(k)) for i,j,k in zip(ids,identities,e));h=c.json_hash({'ids':ids,'X':c.array_hash(x),'t':c.array_hash(t),'e':c.array_hash(e),'beta':c.array_hash(beta)})
    return {'cohort':c.Cohort(name,name,disease,'ELIGIBLE',True,identities,eligible,h),'ids':ids,'index':{s:i for i,s in enumerate(ids)},'x':x,'t':t,'e':e,'hash':h}
def take(d,names):
    ix=[d['index'][s] for s in names];return d['x'][ix],d['t'][ix],d['e'][ix]
def outcomes(d):return {k:(float(t),int(e)) for k,t,e in zip(d['ids'],d['t'],d['e'])}
def world(target,regime,cache=None):
    ds=next(a for a in COUNTS if a[0]==target);bs,causal=truth(target);S=spec();mapping=c.json_hash({'synthetic_identity_mapping':S.genes});b=target_beta(target,regime,bs,causal);T=make_data(target,ds,b,'TARGET_'+regime)
    if cache is None:
        src={a[0]:make_data(target,a,bs,'SOURCE') for a in COUNTS if a[1]==ds[1] and a[0]!=target};fits={};timings={};errors={}
        for s,d in src.items():
            st=time.perf_counter()
            try:fits[s]=w.fit_bound_source(d['cohort'],d['x'],d['t'],d['e'],d['ids'],S.genes,S,mapping,c.derived_seed(ROOT,target,s,'source-init'))
            except c.Hold as ex:errors[s]=str(ex)
            timings[s]=time.perf_counter()-st
        cache=(src,fits,timings,errors)
    src,fits,timings,errors=cache;cs=[T['cohort']]+[d['cohort'] for d in src.values()];clear={tuple(sorted((i.lineage,j.lineage))):('CLEAR',c.json_hash({'synthetic_pair':sorted((i.lineage,j.lineage)),'world':target})) for i,j in itertools.combinations(cs,2)};reg=c.split_budget_registry(T['cohort'],c.derived_seed(ROOT,target,'outer-split'));c.require(set(c.validate_transfer_arm(cs,clear,target,tuple(sorted(src)),'EQUAL_ENSEMBLE'))==set(src),'PAIR_ROSTER');return T,S,mapping,cache,cs,clear,reg,b
def support(T,row):
    _,pt,pe=take(T,row['pool']);_,tt,te=take(T,row['test']);r=ev.support_report(hist.evaluation_support(pt,pe,tt,te));ok=r['status']=='PASS' and r['pairs']>=10 and r['distinct_earlier_events']>=2;return bool(ok),r['status'] if not ok and r['status']!='PASS' else 'INSUFFICIENT_CANDIDATE_SUPPORT' if not ok else 'PASS'
def screen_one(target,regime,out,cache=None):
    T,S,mp,cache,cs,clear,reg,b=world(target,regime,cache);src,fits,timing,errors=cache;rows=[]; started=time.perf_counter()
    for row in reg['rows']:
        if row['budget'] not in (10,40):continue
        ok,reason=support(T,row);err=None
        if reg['allocation_feasible_all_folds'][str(row['budget'])]:
            try:x,t,e=take(T,row['training']);tf=c.fit_hallmark(x,row['training'],S.genes,S,mp);z=tf.transform(x,S.genes)
            except c.Hold as ex:err=str(ex)
        else:err='HOLD_ALLOCATION'
        for name in sorted(src):
            st=time.perf_counter();g=None;why=err or errors.get(name)
            if why is None:
                try:c.require(fits[name].fitted.sha256==fits[name].fitted_hash,'HOLD_SOURCE_CHANGED');g=m.confidence_gate(t,e,fits[name].fitted.contribution(z,S),row['gate_seed'])
                except c.Hold as ex:why=str(ex)
            rows.append({'regime':regime,'target':target,'source':name,'rep':row['rep'],'fold':row['fold'],'budget':row['budget'],'gate':g,'failure':why,'geometry_supported':ok,'geometry_status':reason,'gate_seconds':time.perf_counter()-st})
    write(out/f'SCREEN_{target}_{regime}.json',{'synthetic':True,'target_hash':T['hash'],'source_hashes':{k:v['hash'] for k,v in src.items()},'fitted_hashes':{k:v.fitted_hash for k,v in fits.items()},'source_seconds':timing,'source_failures':errors,'registry_hash':reg['sha256'],'target_beta':b.tolist(),'screen_seconds':time.perf_counter()-started,'rows':rows});print('SCREEN',target,regime,len(rows),flush=True);return cache,rows
def summarize(rows):
    result=[]
    for key in sorted({(r['regime'],r['target'],r['source']) for r in rows}):
        a=[r for r in rows if (r['regime'],r['target'],r['source'])==key];groups={b:{(r['rep'],r['fold']):r for r in a if r['budget']==b} for b in (10,40)};c.require(all(len(v)==50 for v in groups.values()),'INCOMPLETE_SCREEN');rr=[r for r in range(10) if all(groups[b][r,f]['gate'] is not None and groups[b][r,f]['geometry_supported'] for f in range(5) for b in (10,40))]
        def auth(b,strict):return sum(r['gate'] is not None and r['gate']['action']!='M0' and (not strict or (r['rep'] in rr and r['geometry_supported'])) for r in groups[b].values())
        q={'regime':key[0],'target':key[1],'source':key[2],'complete_reps_geometry':len(rr),'authorized_10':auth(10,False),'authorized_40':auth(40,False),'strict_auth_upper_10':auth(10,True),'strict_auth_upper_40':auth(40,True),'gate_unknown':sum(r['gate'] is None for r in a)};q['necessary_support_pass']=len(rr)>=8 and min(q['strict_auth_upper_10'],q['strict_auth_upper_40'])>=10;result.append(q)
    return result

def rank_pilot(target,out):
    T,S,mp,cache,cs,clear,reg,beta=world(target,'R2');src,fits,timings,errors=cache;om=outcomes(T);od=lock.outcome_digest(om);plans=[];records=[];times=[];nulls={};sn=tuple(sorted(src));root=out/f'PILOT_{target}';root.mkdir()
    for row in reg['rows']:
        if (row['rep'],row['fold'])!=(0,0):continue
        b=row['budget'];bs=None;bp={};why=None;st=time.perf_counter();ready=reg['allocation_feasible_all_folds'][str(b)];budget=row['training'] if ready else ()
        if ready:
            x,t,e=take(T,budget);xt=T['x'][[T['index'][s] for s in row['test']]]
            try:bs=w.fit_bound_baseline(T['cohort'],reg,0,0,b,x,t,e,budget,S.genes,S,mp);bp={k:v.tolist() for k,v in bs.fitted.predict(xt,S.genes).items()}
            except c.Hold as ex:why=str(ex)
        else:why='HOLD_ALLOCATION'
        times.append({'kind':'baseline','budget':b,'seconds':time.perf_counter()-st,'status':'PASS' if bs is not None else why});arms=[('SINGLE',(s,),None) for s in sn]+[('ENSEMBLE',sn,None)]
        if target=='PAN1' and b==10:
            d=src['PAN2'];seeds=tuple(c.derived_seed(ROOT,target,'PAN2','null',i) for i in range(1,21))
            for i in range(1,21):
                st=time.perf_counter()
                try:nulls[i]=w.fit_bound_null_source(d['cohort'],d['x'],d['t'],d['e'],d['ids'],S.genes,S,mp,c.derived_seed(ROOT,target,'PAN2','source-init'),['SYN']*len(d['ids']),seeds,i)
                except c.Hold as ex:nulls[i]=str(ex)
                times.append({'kind':'null_source','null_id':i,'seconds':time.perf_counter()-st,'status':'PASS' if not isinstance(nulls[i],str) else nulls[i]})
            arms += [('NULL',('PAN2',),i) for i in range(1,21)]
        for arm,names,nid in arms:
            tid=f'{target}_{b}_{arm}_{"_".join(names)}_{nid or 0}';task={'task_id':tid,'target':target,'sources':list(names),'arm':arm,'null_id':nid,'rep':0,'fold':0,'budget':b,'test_ids':list(row['test']),'pool_ids':list(row['pool']),'budget_ids':list(budget),'outcome_sha256':od};st=time.perf_counter();p=dict(bp);g=None;h=c.json_hash({'task':tid,'failure':why});err=why
            if bs is not None:
                h=bs.fitted_hash
                try:
                    if arm=='NULL':sf=nulls[nid];c.require(not isinstance(sf,str),str(sf));ss=[sf]
                    else:c.require(all(s in fits for s in names),'HOLD_SOURCE_FIT');ss=[fits[s] for s in names]
                    decision=w.fit_bound_transfer(cs,clear,target,bs,ss,'EQUAL_ENSEMBLE' if arm=='ENSEMBLE' else 'SINGLE',x,t,e,budget,S.genes,null_control=arm=='NULL');p={k:v.tolist() for k,v in decision.predict(xt,S.genes).items()};g=decision.gate;h=decision.sha256
                except c.Hold as ex:err=str(ex)
            rec={'task_id':tid,'test_ids':task['test_ids'],'fit_sha256':h,'predictions':p,'gate':g,'unavailable':{k:err or 'HOLD_MISSING' for k in lock.METHODS if k not in p}};lock.validate_record(rec,task);plans.append(task);records.append(rec);times.append({'kind':'arm','arm':arm,'budget':b,'seconds':time.perf_counter()-st,'status':'PASS' if g is not None else err})
    freeze=c.json_hash({'synthetic_policy':POLICY,'target':target,'source_hashes':{k:v['hash'] for k,v in src.items()},'target_hash':T['hash'],'registry':reg['sha256']});env=c.json_hash({'python':sys.version,'numpy':np.__version__,'torch':torch.__version__,'platform':platform.platform()});directory=root/'locked';dl=lock.publish_lock(directory,plans,records,freeze_sha256=freeze,fit_environment_sha256=env);bindings={'expected_freeze_sha256':freeze,'expected_fit_environment_sha256':env,'expected_plan_sha256':lock.sha(directory/'TASK_PLAN.json')};lock.verify_lock(directory,dl,**bindings)
    try:ev.official_api()
    except c.Hold as ex:status=str(ex)
    else:
        metrics=ev.evaluate_locked_batch(directory,dl,**bindings,outcomes_by_target={target:om},min_pairs=10,min_events=2,calibration_min_events=10);status='PASS_OFFICIAL_SYNTHETIC_ONLY';write(root/'OFFICIAL_METRICS.json',metrics)
    write(root/'PILOT_RECEIPT.json',{'synthetic':True,'target':target,'status':status,'task_count':len(plans),'complete_predictions':sum(len(r['predictions'])==6 for r in records),'null_count':sum(p['arm']=='NULL' for p in plans),'source_seconds':timings,'source_failures':errors,'timings':times,'prediction_lock_sha256':dl,'bindings':bindings,'clinical_authorization':False});print('PILOT',target,len(plans),status,flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['screen','pilot','all'],default='all');p.add_argument('--target',choices=[a[0] for a in COUNTS],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);st=time.perf_counter();write(a.output/'SYNTHETIC_POLICY.json',POLICY);write(a.output/'ENVIRONMENT.json',{'python':sys.version,'numpy':np.__version__,'torch':torch.__version__,'platform':platform.platform(),'runner_sha256':lock.sha(__file__)})
    if a.mode in ('screen','all'):
        rows=[];cache=None
        for reg in REGIMES:cache,r=screen_one(a.target,reg,a.output,cache);rows.extend(r)
        report=summarize(rows);write(a.output/'SCREEN_SUMMARY.json',report)
        with (a.output/'SCREEN_SUMMARY.tsv').open('x') as f:q=csv.DictWriter(f,fieldnames=list(report[0]),delimiter='\t');q.writeheader();q.writerows(report)
    if a.mode in ('pilot','all'):rank_pilot(a.target,a.output)
    write(a.output/'RUN_RECEIPT.json',{'synthetic_only':True,'mode':a.mode,'target':a.target,'elapsed_seconds':time.perf_counter()-st,'scientific_clinical_fits':False,'full_r06_benchmark':False})
if __name__=='__main__':main()
