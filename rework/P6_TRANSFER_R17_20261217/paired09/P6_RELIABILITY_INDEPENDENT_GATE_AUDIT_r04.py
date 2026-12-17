#!/usr/bin/env python3
"""R04: additive technical synthetic audit of donor-disjoint gate validation.
No clinical authorization. Read-only R03 benchmark parent. No outcome-driven retries."""
import argparse, collections, hashlib, importlib, importlib.metadata as md, json, math, pathlib, sys, tempfile, time, zipfile, fcntl
PIN = {'P6_06B_SIM_EVAL_CONTRACT_r01.py': '026ffb93c9ea63cd3262dce2c99c8801dd06104faa1cc9a0f2590bbf7b2151e8', 'p6_clinical_calibration_candidate.py': '224df2d5bd63085803df735b0c608c290ae59ffee7425c5039cc45fcf9ddfc66', 'p6_clinical_core.py': '7e639ba03b6e2a8745f3c428b89812fa3aa7fc2cc1155dc2a07066f20b831344', 'p6_clinical_eval_candidate.py': '355534569dc57c6e3c4aadea28e91c7e65f9f3e37e6a7ac3ca97b81e648d338a', 'p6_clinical_generalization_candidate.py': 'a03641bcf2996ccbbcdb72d292cd014f77aecbd20ab91e3ca652ad808c6b1f14', 'p6_clinical_models.py': 'a6a998d05d025588180936d1d571eeefe82b877e982a0341c44a05ca788384e8', 'p6_clinical_prediction_lock_candidate.py': '1ec171f7f1aa3d585b77966a4043e88045a9a8abb20d868d0630324c01f73397', 'p6_clinical_probability_r08.py': '843f96e27c69e25b9d7a1dcf8c2bf38fe9d510c63c37b678d043ff4389970905', 'p6_reliability_paired_candidate.py': 'baddf2458f7f55b744783fb764f5ded53223925332e4735df069540f32da0bb1', 'test_reliability_candidate.py': '4224e955287b3c1b933a7eb437c48f653c94e9677874fff365aa19e75c7dd980', 'P6_RELIABILITY_MULTIWORLD_RUNNER_r03.py': '2d5772f04d0689840ad0d35d255e8e3bab4859a9aee4b78b7b61cff724c4ec9b', 'R04_AGGREGATE_BINDING.json': '86112e2ca9107afae7b521ad421eb1547298bfaaf4877370d16b50a29cd1da23', 'ENGINE_SHA256.json': 'f77ce0cf9ee37060fa50d7d733bd75fdb1ec64c80b2062905f040864f4959e5e'}
PREFIX='P6_RELIABILITY_INDEPENDENT_GATE_AUDIT_R04'
PARENT='P6_RELIABILITY_MULTIWORLD_RUNNER_R03'
POLICY={'status':'POST_BENCHMARK_TECHNICAL_SENSITIVITY_ONLY','split':'TWO_FIXED_SENSITIVITIES: EXACT_PARENT_INNER_FOLD_0 (ABOUT_1/3_VALIDATION) AND INDEPENDENT_STRATIFIED_FOLD_0 (ABOUT_1/2_VALIDATION); REST_DEVELOPMENT; NO_SPLIT_SEARCH','fit':'FIXED_EVENT_NORMALIZED_RIDGE_LAMBDA_1; TRAIN_ONLY_RELIABILITY_AND_TRANSFORMS','validation':'GATE_VALIDATION_DONOR_DISJOINT_FROM_DEVELOPMENT; MIN_2_EVENTS_AND_10_STRICT_COMPARABLE_PAIRS','gate':'HISTORICAL_999_PERMUTATION_SIGN_POLICY_ON_HELD_OUT_ROWS','transfer':'SPLIT_MODEL_AS_VALIDATED; FULL_REFIT_POLICY_SEPARATE_SENSITIVITY','fallback':'EXACT_LOCKED_R03_TARGET_TRAINED_FULL_BUDGET','null':'PERMUTE_JOINT_TIME_EVENT_ONLY_WITHIN_DEVELOPMENT_SOURCE; TARGET_VALIDATION_OUTCOMES_NOT_USED_FOR_FIT','reference':'SAME_R03_OUTER_POOL_TAU_IPCW_UNO','clinical_authorization':False}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def req(ok,msg):
    if not ok:raise ValueError(msg)

def parent_import(path):
    for name,h in PIN.items():req((path/name).is_file() and sha(path/name)==h,'HOLD_PARENT_CODE_HASH:'+name)
    sys.path.insert(0,str(path))
    return importlib.import_module('P6_RELIABILITY_MULTIWORLD_RUNNER_r03')

def snapshot(root):
    p=[root/n for n in ('MANIFEST.json','TASK_PLAN.json','PREDICTION_LOCK.json','EVAL_MANIFEST.json')]
    for d in ('FIT','EVAL'):p.extend(sorted((root/d).glob('*.json')))
    return {str(x.relative_to(root)):sha(x) for x in p}

def verify_parent(R,root):
    before=snapshot(root);m=read(root/'MANIFEST.json');plan=read(root/'TASK_PLAN.json');l=read(root/'PREDICTION_LOCK.json');em=read(root/'EVAL_MANIFEST.json')
    req(m['profile']=='BENCHMARK' and m['synthetic_only'] is True and m['clinical_authorization'] is False and l['clinical_authorization'] is False,'HOLD_PARENT_SCOPE')
    req(m['code']==R.code_binding() and m['fit_environment']==R.environment() and em['environment']==R.environment(),'HOLD_PARENT_ENV')
    req(m['plan_sha256']==R.json_hash(plan)==l['plan_sha256'] and plan==R.plans('BENCHMARK'),'HOLD_PARENT_PLAN')
    req(l['binding']==R.json_hash(m) and em['prediction_lock_sha256']==sha(root/'PREDICTION_LOCK.json'),'HOLD_PARENT_LOCK')
    req(em['reference']==md.version('scikit-survival') and em['sklearn']==md.version('scikit-learn'),'HOLD_PARENT_REFERENCE_ENV')
    ids={t['key'] for t in plan}
    req(ids==set(l['fit_receipts'])=={p.stem for p in (root/'FIT').glob('*.json')}=={p.stem for p in (root/'EVAL').glob('*.json')},'HOLD_PARENT_INCOMPLETE')
    for t in plan:
        k=t['key'];fp=root/'FIT'/(k+'.json');ep=root/'EVAL'/(k+'.json')
        req(sha(fp)==l['fit_receipts'][k],'HOLD_PARENT_FIT_SHA')
        R.validate_fit(t,R.receipt(fp,R.json_hash(m),k));R.validate_eval(t,R.receipt(ep,R.json_hash(em),k))
    return plan,before,R.json_hash(m),R.json_hash(em)

def audit_plan(R,plan):
    tasks=[]
    for t in plan:
        _,_,_,e,_,_=R.world(t['scenario'],t['dimension'],t['world_id'])
        half=R.stratified(t['train'],e,2,R.seed('independent_gate_half_v1',t['scenario'],t['world_id'],t['pop'],t['fold'],t['budget']))[0]
        for label,va in [('ONE_THIRD',t['inner'][0]),('ONE_HALF',half)]:
            tasks.append({**t,'parent_key':t['key'],'key':t['key']+'_'+label,'gate_split':label,'gate_validation':sorted(va)})
    req(len({t['key'] for t in tasks})==len(tasks),'HOLD_AUDIT_PLAN')
    return tasks

def gate_decision(R,t,e,s,seed):
    np=R.np
    from p6_clinical_models import strict_train_c
    _,pairs=strict_train_c(t,e,s)
    if int(np.sum(e))<2 or pairs<10:
        return {'status':'NOT_EVALUABLE_VALIDATION_SUPPORT','action':'M0','forced':None,'p':None,'comparable_pairs':pairs,'validation_events':int(np.sum(e))}
    decision=R.confidence_gate(t,e,s,seed)
    return {**decision,'status':'EVALUABLE_VALIDATION_GATE','validation_events':int(np.sum(e))}

def fit_dev(R,source,target,ids,genes,arm,td,ed):
    # NO validation/test argument. Fit features and coefficients only on dev donors.
    sf=R.fit_transform(source,genes,arm);tf=R.fit_transform(target,genes,arm)
    beta,diag=R.Breslow(sf.apply(source,genes),td,ed).fit_ridge(1.)
    return beta,tf,{'source_transform':sf.sha256,'target_transform':tf.sha256,'beta':R.array_hash(beta),'dev_ids':R.json_hash(ids),'source_outcomes':R.json_hash({'t':R.array_hash(td),'e':R.array_hash(ed)}),'diagnostics':diag}

def fit_block(R,task,parent):
    start=time.monotonic();np=R.np;k=task['key']
    req(parent['status']=='FIT_BLOCK_COMPLETE','HOLD_BENCHMARK_UNSUPPORTED')
    a,b,t,e,names,_=R.world(task['scenario'],task['dimension'],task['world_id']);tr=task['train'];te=task['test'];p=task['p']
    req(parent['train_ids']==[names[i] for i in tr] and parent['test_ids']==[names[i] for i in te],'HOLD_PARENT_ROSTER')
    req(parent['train_outcome_hash']==R.json_hash({'t':R.array_hash(t[tr]),'e':R.array_hash(e[tr])}),'HOLD_PARENT_OUTCOMES')
    va=task['gate_validation'];dev=sorted(set(tr)-set(va));req(not set(dev)&set(va) and not(set(dev)|set(va))&set(te) and set(dev)|set(va)==set(tr),'HOLD_DONOR_SPLIT')
    g=tuple('G%05d'%j for j in range(p));dn=tuple(names[i] for i in dev)
    td,ed=t[dev],e[dev];tv,ev=t[va],e[va]
    x,y=a[dev,:p],b[dev,:p];lookup={(r['direction'],r['arm'],r['null_index']):r for r in parent['rows']}
    req(len(lookup)==130,'HOLD_PARENT_ARMS')
    conf=R.Config(k=task['k'],controls=20,root=R.seed('independent_gate_dev_controls_v1',k))
    try:rel=R.fit_reliability(x,y,dn,dn,g,dn,conf);relerr=None
    except R.Hold as ex:rel=None;relerr=str(ex)
    rows=[]
    def one(armname,j,d,src,tgt,full_target):
        orig=lookup[d,armname,j]
        base={**{v:orig[v] for v in ('direction','arm','null_index')},'original_gate':orig['gate'],'parent_predictions_hash':R.json_hash(orig['predictions'])}
        if 'TARGET_TRAINED' not in orig['predictions']:return {**base,'status':'HOLD_PARENT_TARGET','decision':None,'predictions':{}}
        fallback=orig['predictions']['TARGET_TRAINED']
        record={**base,'status':'CAPTURED','decision':None,'predictions':{'TARGET_TRAINED':fallback,'OLD_GATED':orig['predictions'].get('GATED')}}
        try:
            if armname=='STRUCTURAL_ALL':arm=R.Arm(tuple(range(len(g))),R.readonly(np.ones(len(g))));rhash='STRUCTURAL_ALL'
            else:
                req(rel is not None and armname in rel.arm_table,relerr or 'HOLD_DEV_ARM')
                arm=rel.arm_table[armname];rhash=rel.sha256
            if j is None:st,se=td,ed
            else:
                perm=R.rng('independent_gate_null_dev_only_v1',k,j).permutation(len(dev));st,se=td[perm],ed[perm]
            beta,tf,receipt=fit_dev(R,src,tgt,dn,g,arm,st,se)
            ds=R._score(tf.apply(tgt,g),beta)
            dev_app=gate_decision(R,td,ed,ds,R.seed('dev_apparent_gate_v1',k,d,armname,j))
            vs=R._score(tf.apply(full_target[va,:p],g),beta)
            dec=gate_decision(R,tv,ev,vs,R.seed('independent_gate_validation_v1',k,d,armname,j))
            strict=R._score(tf.apply(full_target[te,:p],g),beta)
            if dec['action']=='M0':sp=rp=fallback
            else:
                sign=1 if dec['action']=='POS' else -1
                sp=(sign*strict).tolist()
                raw=orig['predictions'].get('RAW_SOURCE')
                rp=(sign*np.asarray(raw)).tolist() if raw is not None else None
            record.update(decision=dec,dev_apparent_gate=dev_app,dev_fit=receipt,reliability_hash=rhash,arm_hash=arm.sha256,validation_score_hash=R.array_hash(vs))
            record['predictions'].update(SPLIT_SOURCE_RAW=strict.tolist(),INDEPENDENT_SPLIT_GATE=sp,INDEPENDENT_FULL_REFIT_GATE=rp)
        except (R.Hold,ValueError) as ex:
            # Unexpected programmer errors remain fatal; explicitly recognized HOLD only.
            if not str(ex).startswith('HOLD_'):raise
            record.update(status='HOLD_DEV_FIT',reason=str(ex),decision={'status':'NOT_EVALUABLE_DEV_FIT','action':'M0','p':None,'forced':None})
            record['predictions'].update(INDEPENDENT_SPLIT_GATE=fallback,INDEPENDENT_FULL_REFIT_GATE=fallback)
        return record
    for armname,j in [(arm,None) for arm in R.ARMS]+[('WEIGHTED',j) for j in range(20)]:
        for d,src,tgt,ft in [('ARRAY_TO_RNA',x,y,b),('RNA_TO_ARRAY',y,x,a)]:
            rows.append(one(armname,j,d,src,tgt,ft))
    req(len(rows)==130,'HOLD_ROWS')
    return {'key':k,'dev_ids':list(dn),'validation_ids':[names[i] for i in va],'test_ids':parent['test_ids'],'dev_events':int(ed.sum()),'validation_events':int(ev.sum()),'rows':rows,'seconds':time.monotonic()-start}

def check_block(R,task,f,parent):
    req(f['key']==task['key'] and len(f['rows'])==130 and f['test_ids']==parent['test_ids'],'HOLD_NEW_BLOCK')
    d=set(f['dev_ids']);v=set(f['validation_ids']);test=set(f['test_ids'])
    req(not(d&v or d&test or v&test) and d|v==set(parent['train_ids']),'HOLD_NEW_SPLIT')
    expected=[parent['train_ids'][task['train'].index(i)] for i in task['gate_validation']]
    req(f['validation_ids']==expected,'HOLD_PLANNED_GATE_SPLIT')
    lookup={(r['direction'],r['arm'],r['null_index']):r for r in parent['rows']}
    req(len({(r['direction'],r['arm'],r['null_index']) for r in f['rows']})==130,'HOLD_ROW_KEYS')
    for row in f['rows']:
        old=lookup[row['direction'],row['arm'],row['null_index']];q=row['predictions']
        req(row['parent_predictions_hash']==R.json_hash(old['predictions']) and row['original_gate']==old['gate'],'HOLD_PARENT_PREDICTION_CHANGE')
        for val in q.values():
            if val is not None:req(len(val)==len(test) and R.np.isfinite(val).all(),'HOLD_NEW_PREDICTIONS')
        if q:
            req(q['TARGET_TRAINED']==old['predictions']['TARGET_TRAINED'] and q['OLD_GATED']==old['predictions'].get('GATED'),'HOLD_BASELINE_CHANGE')
            if row['decision']['action']=='M0':req(q['INDEPENDENT_SPLIT_GATE']==q['INDEPENDENT_FULL_REFIT_GATE']==q['TARGET_TRAINED'],'HOLD_FALLBACK')
            if 'dev_fit' in row:req(row['dev_fit']['dev_ids']==R.json_hash(tuple(f['dev_ids'])),'HOLD_DEV_SCOPE')

def evaluate(R,task,f,old_eval):
    np=R.np;_,_,t,e,_,_=R.world(task['scenario'],task['dimension'],task['world_id']);pt,pe=t[task['pool']],e[task['pool']];tt,ee=t[task['test']],e[task['test']]
    s=R.H.evaluation_support(pt,pe,tt,ee);sr=R.E.support_report(s)
    valid=s.status=='PASS' and sr['pairs']>=R.POLICY['min_pairs'] and sr['distinct_earlier_events']>=R.POLICY['min_events']
    official,Surv=R.E.official_api();a,b=Surv.from_arrays(pe.astype(bool),pt),Surv.from_arrays(ee.astype(bool),tt)
    old={(r['direction'],r['arm'],r['null_index']):r for r in old_eval['rows']}
    rows=[]
    for r in f['rows']:
        q={m:None for m in ('TARGET_TRAINED','OLD_GATED','INDEPENDENT_SPLIT_GATE','INDEPENDENT_FULL_REFIT_GATE')}
        if valid:
            for m,v in r['predictions'].items():
                if v is None:continue
                local=R.H.uno_on_support(s,v);ref=float(official(a,b,np.asarray(v,float),tau=s.tau,tied_tol=R.H.TOL)[0])
                req(math.isfinite(ref) and abs(ref-local)<=1e-12,'HOLD_UNO_REFERENCE_MISMATCH');q[m]=ref
        oo=old[r['direction'],r['arm'],r['null_index']]['uno_primary']['uno']
        req(q['TARGET_TRAINED']==oo['TARGET_TRAINED'] and q['OLD_GATED']==oo['GATED'],'HOLD_ORIGINAL_UNO_CHANGED')
        rows.append({k:r[k] for k in ('direction','arm','null_index','status','original_gate','decision')}|{'uno':q,'reason':r.get('reason'),'dev_apparent_gate':r.get('dev_apparent_gate')})
    return {'key':task['key'],'support_status':s.status,'rows':rows}

def summarize(plan,fit,evals):
    groups=collections.defaultdict(collections.Counter);blocks=[]
    for t in plan:
        k=t['key'];f=fit[k];b=evals[k];blocks.append({**{m:t[m] for m in ('scenario','panel','budget','world_id','gate_split')},'task_key':k,'dev_events':f['dev_events'],'gate_validation_events':f['validation_events'],'n_dev':len(f['dev_ids']),'n_gate':len(f['validation_ids']),'seconds':f['seconds']})
        for r in b['rows']:
            cat='|'.join((t['scenario'],str(t['budget']),t['panel'],t['gate_split'],'ordinary' if r['null_index'] is None else 'source_null_development'))
            c=groups[cat];c['rows']+=1;d=r['decision'];old=r['original_gate'];u=r['uno']
            if old is not None:c['apparent_gate_available']+=1;c['apparent_gate_allowed']+=int(old['action']!='M0')
            if r.get('dev_apparent_gate'):
                c['dev_apparent_evaluable']+=int(r['dev_apparent_gate']['status']=='EVALUABLE_VALIDATION_GATE');c['dev_apparent_allowed']+=int(r['dev_apparent_gate']['action']!='M0')
            if d:
                c['independent_status:'+d['status']]+=1
                if d['status']=='EVALUABLE_VALIDATION_GATE':c['independent_gate_evaluable']+=1
                c['independent_gate_allowed']+=int(d['action']!='M0')
            if r['reason']:c['failure:'+r['reason'].split(':')[0]]+=1
            for method in ('OLD_GATED','INDEPENDENT_SPLIT_GATE','INDEPENDENT_FULL_REFIT_GATE'):
                if u[method] is not None and u['TARGET_TRAINED'] is not None:
                    diff=u[method]-u['TARGET_TRAINED'];c[method+':paired']+=1;c[method+':harm']+=int(diff<-1e-12);c[method+':delta_sum']+=diff
                    allowed=old is not None and old['action']!='M0' if method=='OLD_GATED' else d is not None and d['action']!='M0'
                    if allowed:c[method+':allowed_paired']+=1;c[method+':allowed_harm']+=int(diff<-1e-12)
    return {'blocks':blocks,'group_counts':{k:dict(v) for k,v in sorted(groups.items())}}

def selftest(R):
    np=R.np
    # Fit independent of validation/test mutations; input boundary explicit.
    q=np.random.default_rng(27);a=q.normal(size=(18,48));b=q.normal(size=(18,48))
    t=np.arange(1.,19.);e=np.array([1,0,1]*6);g=tuple('G%05d'%j for j in range(48));ids=tuple('S%03d'%i for i in range(12))
    arm=R.Arm(tuple(range(48)),R.readonly(np.ones(48)))
    z,tf,r=fit_dev(R,a[:12],b[:12],ids,g,arm,t[:12],e[:12]);a[12:]+=100;b[12:]-=100;t[12:]+=100
    zz,tf2,rr=fit_dev(R,a[:12],b[:12],ids,g,arm,t[:12],e[:12])
    req(r==rr and np.array_equal(z,zz) and tf.sha256==tf2.sha256,'HOLD_VALIDATION_MUTATION')
    d=gate_decision(R,np.arange(1.,5.),np.array([1,1,0,0]),np.arange(4.),33)
    req(d['status']=='NOT_EVALUABLE_VALIDATION_SUPPORT' and d['action']=='M0','HOLD_SMALL_GATE')
    d=gate_decision(R,np.arange(1.,13.),np.ones(12,int),-np.arange(12.),33)
    req(d['status']=='EVALUABLE_VALIDATION_GATE' and d['action']=='POS','HOLD_PERFECT_GATE')
    print('SELF_TEST PASS (mutation, minimum gate support, known positive gate)',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runner-dir',type=pathlib.Path,default=pathlib.Path.home()/'Downloads'/PARENT);p.add_argument('--parent-root',type=pathlib.Path,default=pathlib.Path.home()/'P6_RELIABILITY_SYNTHETIC_RUNS'/(PARENT+'_BENCHMARK'));p.add_argument('--output',type=pathlib.Path,default=pathlib.Path.home()/'P6_RELIABILITY_SYNTHETIC_RUNS'/PREFIX);p.add_argument('--self-test',action='store_true');a=p.parse_args()
    R=parent_import(a.runner_dir.resolve());selftest(R)
    if a.self_test:return
    R.E.official_api();parent_plan,before,pb,eb=verify_parent(R,a.parent_root);plan=audit_plan(R,parent_plan)
    a.output.mkdir(parents=True,exist_ok=True)
    with (a.output/'RUN_LOCK').open('a') as lockfile:
        fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
        m={'policy':POLICY,'parent_snapshot':before,'parent_plan_sha256':R.json_hash(parent_plan),'audit_plan_sha256':R.json_hash(plan),'code_sha256':sha(pathlib.Path(__file__)),'environment':R.environment()}
        R.confirm_or_write(a.output/'MANIFEST.json',m);binding=R.json_hash(m)
        fit={};ev={}
        for t in plan:
            k=t['key'];orig=R.receipt(a.parent_root/'FIT'/(t['parent_key']+'.json'),pb,t['parent_key']);path=a.output/'FIT'/(k+'.json')
            if path.exists():f=R.receipt(path,binding,k)
            else:
                req(not(a.output/'PREDICTION_LOCK.json').exists(),'HOLD_MISSING_LOCKED_GATE_FIT');f=fit_block(R,t,orig);check_block(R,t,f,orig);R.write_receipt(path,binding,k,f)
            check_block(R,t,f,orig);fit[k]=f;print('FIT',len(fit),'/',len(plan),t['scenario'],t['budget'],t['panel'],t['gate_split'],flush=True)
        predlock={'binding':binding,'fit_receipts':{k:sha(a.output/'FIT'/(k+'.json')) for k in fit}}
        R.confirm_or_write(a.output/'PREDICTION_LOCK.json',predlock)
        ebind=R.json_hash({'prediction_lock':sha(a.output/'PREDICTION_LOCK.json'),'parent_eval_binding':eb})
        for t in plan:
            k=t['key'];path=a.output/'EVAL'/(k+'.json')
            if path.exists():v=R.receipt(path,ebind,k)
            else:
                v=evaluate(R,t,fit[k],R.receipt(a.parent_root/'EVAL'/(t['parent_key']+'.json'),eb,t['parent_key']));R.write_receipt(path,ebind,k,v)
            ev[k]=v;print('EVAL',len(ev),'/',len(plan),flush=True)
        req(snapshot(a.parent_root)==before,'HOLD_PARENT_CHANGED')
        s=summarize(plan,fit,ev);s.update(status='PASS_SYNTHETIC_INDEPENDENT_GATE_AUDIT',policy=POLICY,parent_files_unchanged=True,original_uno_replay=True,fit_blocks=len(fit),eval_blocks=len(ev),parent_lock_sha256=before['PREDICTION_LOCK.json'])
        rd=pathlib.Path(tempfile.mkdtemp(prefix=PREFIX+'_',dir=a.output));R.publish(rd/'SUMMARY.json',s)
        with zipfile.ZipFile(rd/(rd.name+'_review.zip'),'x',zipfile.ZIP_DEFLATED) as z:
            z.write(rd/'SUMMARY.json','SUMMARY.json')
            z.write(a.output/'MANIFEST.json','MANIFEST.json')
            z.write(a.output/'PREDICTION_LOCK.json','PREDICTION_LOCK.json')
            z.writestr('EVAL_ROWS.json',json.dumps(ev,allow_nan=False))
        print('STATUS:',s['status']);print('REVIEW_ZIP:',rd/(rd.name+'_review.zip'))
if __name__=='__main__':main()
