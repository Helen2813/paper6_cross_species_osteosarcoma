"""R07 adaptations of synthetic R03/R04. Explicit slices replace world lookup.
R03 full budget models and R04 disjoint development fits retain their original rules.
"""
from P6_RELIABILITY_MULTIWORLD_RUNNER_r03 import *
from P6_RELIABILITY_INDEPENDENT_GATE_AUDIT_r04 import req,fit_dev,gate_decision
def capture(task,a,b,t,e,names,g,times):
    start=time.monotonic()
    if task['reasons']:return {'key':task['key'],'status':'NOT_EVALUABLE_BUDGET','reasons':task['reasons'],'rows':[],'seconds':0.}
    tr=task['train'];te=task['test'];pool=task['pool'];p=task['p']
    # Only train rows and train labels reach any fit. Test expression of target is
    # used solely for scoring; pool outcomes only define predeclared metric grid.
    x,y=a[tr,:p],b[tr,:p];tt,ee=t[tr],e[tr];n=tuple(names[i] for i in tr)
    inner=[[tr.index(i) for i in v] for v in task['inner']]
    conf=Config(k=task['k'],controls=20,root=seed('controls',task['key']))
    parts=cache_partitions(x,y,g,n,inner,conf)
    rows=[];weighted=None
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
    return {'key':task['key'],'status':'FIT_BLOCK_COMPLETE','rows':rows,'times':times,'control_realization':control,'train_ids':list(n),'test_ids':[names[i] for i in te],'train_event_count':int(ee.sum()),
            'train_outcome_hash':json_hash({'t':array_hash(tt),'e':array_hash(ee)}),'seconds':time.monotonic()-start}

def split_capture(R,task,parent,a,b,t,e,names,g):
    start=time.monotonic();np=R.np;k=task['key']
    req(parent['status']=='FIT_BLOCK_COMPLETE','HOLD_BENCHMARK_UNSUPPORTED')
    tr=task['train'];te=task['test'];p=task['p']
    req(parent['train_ids']==[names[i] for i in tr] and parent['test_ids']==[names[i] for i in te],'HOLD_PARENT_ROSTER')
    req(parent['train_outcome_hash']==R.json_hash({'t':R.array_hash(t[tr]),'e':R.array_hash(e[tr])}),'HOLD_PARENT_OUTCOMES')
    va=task['gate_validation'];dev=sorted(set(tr)-set(va));req(not set(dev)&set(va) and not(set(dev)|set(va))&set(te) and set(dev)|set(va)==set(tr),'HOLD_DONOR_SPLIT')
    dn=tuple(names[i] for i in dev)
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
        fallback=orig['predictions'].get('TARGET_TRAINED')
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
            record['dev_raw_hash']=R.array_hash(strict)
            if fallback is None:
                # Keep the independent diagnostic, but mark the policy as unavailable.
                return {**base,'status':'HOLD_PARENT_TARGET','decision':None,'predictions':{},
                    'dev_fit':receipt,'validation_score_hash':R.array_hash(vs),'dev_raw_hash':R.array_hash(strict),
                    'diagnostic_only':dec}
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
            if fallback is None:return {**base,'status':'HOLD_PARENT_TARGET','decision':None,'predictions':{},'dev_error':str(ex)}
            record.update(status='HOLD_DEV_FIT',reason=str(ex),decision={'status':'NOT_EVALUABLE_DEV_FIT','action':'M0','p':None,'forced':None})
            record['predictions'].update(INDEPENDENT_SPLIT_GATE=fallback,INDEPENDENT_FULL_REFIT_GATE=fallback)
        return record
    for armname,j in [(arm,None) for arm in R.ARMS]+[('WEIGHTED',j) for j in range(20)]:
        for d,src,tgt,ft in [('ARRAY_TO_RNA',x,y,b),('RNA_TO_ARRAY',y,x,a)]:
            rows.append(one(armname,j,d,src,tgt,ft))
    req(len(rows)==130,'HOLD_ROWS')
    return {'key':k,'dev_ids':list(dn),'validation_ids':[names[i] for i in va],'test_ids':parent['test_ids'],'dev_events':int(ed.sum()),'validation_events':int(ev.sum()),'rows':rows,'seconds':time.monotonic()-start}

def official(task,fit,t,e,names,groups):
    if fit['status']=='NOT_EVALUABLE_BUDGET':return {'key':task['key'],'status':'NOT_EVALUABLE_BUDGET','rows':[]}
    tr=task['train'];te=task['test'];pool=task['pool'];pop=list(groups[task['pop']])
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

