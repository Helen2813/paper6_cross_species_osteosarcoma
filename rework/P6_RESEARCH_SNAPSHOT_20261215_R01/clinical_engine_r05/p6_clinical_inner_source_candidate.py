"""R04 diagnostic candidate. Source-only and inner-fold replay; no clinical CLI.
Additive to R03. Diagnostic predictions must be independently pinned before
scoring. Neither diagnostic quality nor stability can select a primary source.
"""
from collections import Counter
import math
import numpy as np
from p6_clinical_core import (require, Hold, ids, matrix, outcomes, json_hash, array_hash,
    cohort_binding, validate_source_binding, validate_budget_binding, fit_hallmark,
    strata_folds, derived_seed)
from p6_clinical_models import (Breslow, LAMBDAS, FIXED_LAMBDA, confidence_gate,
    fit_source, mlp_score)
from p6_clinical_prediction_lock_candidate import (M0,MF,POS,NEG,SIGN,GATE,METHODS,
    validate_record,valid_hash,write_new,read,sha,outcome_digest)
from p6_clinical_generalization_candidate import _parents
from p6_clinical_eval_candidate import score_on_support,official_api
import P6_06B_SIM_EVAL_CONTRACT_r01 as hist


def _pred(p,n,methods=METHODS):
    require(isinstance(p,dict) and set(p)==set(methods),'HOLD_R04_PREDICTION_METHODS')
    a={k:np.asarray(v,dtype=float) for k,v in p.items()}
    require(all(v.shape==(n,) and np.isfinite(v).all() for v in a.values()),'HOLD_R04_PREDICTION_VALUES')
    return a


def _routed(p,g):
    require(g['forced'] in ('POS','NEG') and g['action'] in ('M0',g['forced']),'HOLD_R04_GATE')
    orient=POS if g['forced']=='POS' else NEG
    require(np.array_equal(p[POS],-p[NEG]) and np.array_equal(p[SIGN],p[orient]) and
            np.array_equal(p[GATE],p[M0 if g['action']=='M0' else orient]),'HOLD_R04_ROUTING')


def inner_fold_fit(x,t,e,names,xval,val_names,gene_ids,spec,mapping_sha256,lam,sources,gate_seed):
    """No validation outcomes in learner. lam externally selected on full budget
    inner CV; this diagnostic is selection-associated for tuned/fallback M0.
    """
    names=ids(names); val_names=ids(val_names); t,e=outcomes(t,e)
    require(not set(names)&set(val_names),'HOLD_INNER_ID_OVERLAP')
    require(lam in LAMBDAS and len(names)==len(x)==len(t) and len(val_names)==len(xval),'HOLD_INNER_INPUT')
    tf=fit_hallmark(x,names,gene_ids,spec,mapping_sha256)
    z=tf.transform(x,gene_ids); zv=tf.transform(xval,gene_ids)
    model=Breslow(z,t,e); beta,d=model.fit_ridge(lam); fixed,fd=model.fit_ridge(FIXED_LAMBDA)
    sh=tuple(s.sha256 for s in sources); require(sh and len(sh)==len(set(sh)),'HOLD_INNER_SOURCE_ROSTER')
    s=np.mean([a.contribution(z,spec) for a in sources],axis=0)
    v=np.mean([a.contribution(zv,spec) for a in sources],axis=0)
    g=confidence_gate(t,e,s,gate_seed)
    p={M0:np.einsum('ij,j->i',zv,beta,optimize=False),MF:np.einsum('ij,j->i',zv,fixed,optimize=False),POS:v,NEG:-v}
    p[SIGN]=p[POS if g['forced']=='POS' else NEG];p[GATE]=p[M0 if g['action']=='M0' else POS if g['action']=='POS' else NEG]
    _routed(_pred(p,len(val_names)),g)
    require(tuple(a.sha256 for a in sources)==sh,'HOLD_INNER_SOURCE_CHANGED')
    # Return internal objects only to replay the historical CV objective on the
    # permitted budget. No tuning uses the diagnostic Uno C.
    r=dict(train_ids=list(names),validation_ids=list(val_names),transform_sha256=tf.sha256,
        fit_sha256=json_hash({'transform':tf.sha256,'beta':array_hash(beta),'fixed':array_hash(fixed),
            'outcome':json_hash({'t':array_hash(t),'e':array_hash(e)}),'gate':g,'sources':sh}),
        source_hashes=list(sh),gate=g,lambda_selected=lam,diagnostics=[d,fd],
        inactive_pathways=tf.report()['inactive_pathways'],predictions={k:a.tolist() for k,a in p.items()})
    return r,tf,beta


def capture_inner(task,record,decision,cohort,registry,x,time,event,row_ids,gene_ids):
    validate_record(record,task); names=ids(row_ids); t,e=outcomes(time,event); b=decision.baseline
    row=validate_budget_binding(cohort,registry,task['rep'],task['fold'],task['budget'],names,e)
    require(cohort.name==task['target'] and list(row['training'])==list(task['budget_ids']) and
        list(row['pool'])==list(task['pool_ids']) and list(row['test'])==list(task['test_ids']),'HOLD_INNER_TASK_REGISTRY')
    x=matrix(x,len(gene_ids)); require(len(x)==len(t)==len(names),'HOLD_INNER_BUDGET_SHAPE')
    require(json_hash(names)==b.transform.train_ids_sha256 and array_hash(x)==b.transform.train_x_sha256 and
        json_hash({'t':array_hash(t),'e':array_hash(e)})==b.training_outcome_sha256,'HOLD_INNER_BUDGET_BINDING')
    require(decision.sha256==record['fit_sha256'] and decision.gate==record['gate'] and set(record['predictions'])==set(METHODS),'HOLD_INNER_PARENT_FIT')
    g=decision.gate; arm='EQUAL_ENSEMBLE' if task['arm']=='ENSEMBLE' else 'SINGLE'
    require(g.get('bound_sources')==list(task['sources']) and g.get('arm')==arm and g.get('seed')==row['gate_seed'] and
        g.get('null_control') is (task['arm']=='NULL') and g.get('null_id')==task['null_id'] and
        (task['arm']!='NULL' or valid_hash(g.get('null_receipt_sha256'))),'HOLD_INNER_ARM_BINDING')
    require(tuple(s.sha256 for s in decision.sources)==decision.source_hashes,'HOLD_INNER_SOURCE_CHANGED')
    # Replay the *selected* lambda exactly at each historical inner split.
    # Selection score check uses the original permitted budget CV log-likelihood,
    # not any outer or clinical performance metric.
    rs=[]; cvsum=0.
    for k,va in enumerate(row['inner_validation']):
        mask=np.array([n not in set(va) for n in names]); tr=tuple(n for n,m in zip(names,mask) if m)
        vn=tuple(n for n,m in zip(names,mask) if not m)
        seed=derived_seed(row['gate_seed'],'R04_INNER_GATE',k)
        q,tf,beta=inner_fold_fit(x[mask],t[mask],e[mask],tr,x[~mask],vn,gene_ids,b.transform.spec,b.transform.mapping_sha256,b.lam,decision.sources,seed)
        require(tf.sha256==b.inner_transform_hashes[k],'HOLD_INNER_TRANSFORM_REPLAY')
        z=tf.transform(x,gene_ids)
        cvsum+=Breslow(z,t,e).ell_grad(beta)[0]-Breslow(z[mask],t[mask],e[mask]).ell_grad(beta)[0]
        rs.append(q)
    cv=float(cvsum/e.sum()); expected=float(b.cv_scores[LAMBDAS.index(b.lam)])
    require(abs(cv-expected)<=1e-10,'HOLD_INNER_CV_REPLAY')
    d=dict(task_id=task['task_id'],parent_record_sha256=json_hash(record),status='CAPTURED',reason=None,
        registry_sha256=registry['sha256'],lambda_selected=b.lam,cv_selected_replay=cv,cv_selected_original=expected,
        selection_scope='INNER_VALIDATION_SELECTION_ASSOCIATED_NOT_INDEPENDENT',folds=rs)
    return validate_inner(task,record,d)


def unavailable_inner(task,record,reason):
    return validate_inner(task,record,dict(task_id=task['task_id'],parent_record_sha256=json_hash(record),status='UNAVAILABLE',reason=reason,registry_sha256=None,lambda_selected=None,cv_selected_replay=None,cv_selected_original=None,selection_scope=None,folds=[]))


def validate_inner(task,record,d):
    validate_record(record,task)
    require(set(d)=={'task_id','parent_record_sha256','status','reason','registry_sha256','lambda_selected','cv_selected_replay','cv_selected_original','selection_scope','folds'},'HOLD_INNER_SCHEMA')
    require(d['task_id']==task['task_id'] and d['parent_record_sha256']==json_hash(record),'HOLD_INNER_PARENT')
    if d['status']=='UNAVAILABLE':
        require(isinstance(d['reason'],str) and d['reason'].strip() and not d['folds'] and all(d[k] is None for k in ('registry_sha256','lambda_selected','cv_selected_replay','cv_selected_original','selection_scope')),'HOLD_INNER_UNAVAILABLE');return d
    require(d['status']=='CAPTURED' and d['reason'] is None and valid_hash(d['registry_sha256']) and d['lambda_selected'] in LAMBDAS and d['selection_scope']=='INNER_VALIDATION_SELECTION_ASSOCIATED_NOT_INDEPENDENT' and len(d['folds'])==3,'HOLD_INNER_STATUS')
    require(all(math.isfinite(d[k]) for k in ('cv_selected_replay','cv_selected_original')) and abs(d['cv_selected_replay']-d['cv_selected_original'])<=1e-10,'HOLD_INNER_CV_REPLAY')
    budget=set(task['budget_ids']);seen=set();sh=None
    for f in d['folds']:
        tr,va=map(ids,(f['train_ids'],f['validation_ids'])); require(tr and va and not set(tr)&set(va) and set(tr+va)==budget and not seen&set(va),'HOLD_INNER_PARTITION')
        seen.update(va); require(f['lambda_selected']==d['lambda_selected'] and valid_hash(f['fit_sha256']) and valid_hash(f['transform_sha256']),'HOLD_INNER_FIT_RECEIPT')
        q=tuple(f['source_hashes']);require(q and all(valid_hash(h) for h in q) and len(q)==len(set(q)),'HOLD_INNER_SOURCE_ROSTER')
        if sh is None:sh=q
        require(q==sh,'HOLD_INNER_SOURCE_DRIFT'); _routed(_pred(f['predictions'],len(va)),f['gate'])
    require(seen==budget,'HOLD_INNER_PARTITION');return d


def publish_inner(path,directory,parent_sha,diagnostics,**bindings):
    plan,records=_parents(directory,parent_sha,bindings); by={r['task_id']:r for r in diagnostics}
    require(len(by)==len(diagnostics) and set(by)==set(plan),'HOLD_INNER_ROSTER')
    shared={}
    for k,d in by.items():
        validate_inner(plan[k],records[k],d)
        if d['status']=='CAPTURED':
            task=plan[k];key=(task['target'],task['rep'],task['fold'],task['budget']); sig=json_hash([d['lambda_selected'],[(f['train_ids'],f['validation_ids'],f['transform_sha256'],f['predictions'][M0],f['predictions'][MF]) for f in d['folds']]])
            require(shared.setdefault(key,sig)==sig,'HOLD_INNER_SHARED_BASELINE')
    write_new(path,dict(scope='R04_INNER_DIAGNOSTIC_PREDICTIONS_ONLY',parent_lock_sha256=parent_sha,bindings=bindings,records=diagnostics,scientific_metrics_computed=False));return sha(path)


def _rows(om,n):return hist.survival([om[i][0] for i in n],[om[i][1] for i in n])


def evaluate_inner(path,expected_sha,directory,parent_sha,*,outcomes_by_target,min_pairs,min_events,**bindings):
    official_api();require(sha(path)==expected_sha,'HOLD_INNER_DIGEST');d=read(path)
    require(d['scope']=='R04_INNER_DIAGNOSTIC_PREDICTIONS_ONLY' and d['parent_lock_sha256']==parent_sha and d['bindings']==bindings and d['scientific_metrics_computed'] is False,'HOLD_INNER_LOCK')
    plan,records=_parents(directory,parent_sha,bindings);by={r['task_id']:r for r in d['records']};require(len(by)==len(d['records']) and set(by)==set(plan),'HOLD_INNER_ROSTER')
    ret=[]
    for k,task in sorted(plan.items()):
        a=validate_inner(task,records[k],by[k]);om=outcomes_by_target[task['target']];require(outcome_digest(om)==task['outcome_sha256'] and set(om)==set(task['test_ids'])|set(task['pool_ids']),'HOLD_INNER_OUTCOME_IDENTITY')
        base={q:task[q] for q in ('task_id','target','sources','arm','null_id','rep','fold','budget')};base.update(status=a['status'],lambda_selected=a['lambda_selected'])
        if a['status']=='UNAVAILABLE':ret.append(dict(base,reason=a['reason'],folds=[],inner_minus_outer={m:None for m in METHODS}));continue
        pt,pe=_rows(om,task['pool_ids']);tt,te=_rows(om,task['test_ids'])
        bt,be=_rows(om,task['budget_ids']);require(int(be.sum())==task['budget'],'HOLD_INNER_EVENT_BINDING')
        def calc(n,p):
            t,e=_rows(om,n);s=hist.evaluation_support(pt,pe,t,e);v=score_on_support(s,pt,pe,t,e,p,min_pairs=min_pairs,min_events=min_events);v.update(n=len(n),events=int(e.sum()),censors=int((~e).sum()));return v
        outer=calc(task['test_ids'],records[k]['predictions']);folds=[dict(calc(f['validation_ids'],f['predictions']),gate=f['gate'],fit_sha256=f['fit_sha256']) for f in a['folds']]
        require(all(f['support']['tau']==outer['support']['tau'] for f in folds),'HOLD_INNER_TAU_DRIFT')
        means={m:float(np.mean([f['uno'][m] for f in folds])) if all(f['uno'][m] is not None for f in folds) else None for m in METHODS}
        gap={m:means[m]-outer['uno'][m] if None not in (means[m],outer['uno'][m]) else None for m in METHODS}
        partial={m:[f['uno'][m] for f in folds if f['uno'][m] is not None] for m in METHODS}
        ret.append(dict(base,selection_scope=a['selection_scope'],outer=outer,folds=folds,inner_mean_complete=means,inner_mean_available_descriptive={m:float(np.mean(v)) if v else None for m,v in partial.items()},inner_minus_outer=gap,inner_supported_counts={m:len(v) for m,v in partial.items()},outer_gate=records[k]['gate']))
    return ret


def source_plan(cohort,row_ids,event,root_seed):
    ch=validate_source_binding(cohort,row_ids,event); names=ids(row_ids)
    fseed=derived_seed(root_seed,cohort.lineage,'R04_SOURCE_CV_SPLIT')
    fs=strata_folds(names,event,5,fseed); roots=[derived_seed(root_seed,cohort.lineage,'R04_SOURCE_CV_INIT',i) for i in range(5)]
    require(len(set(roots+[fseed]))==6,'HOLD_SOURCE_CV_SEEDS')
    return dict(cohort=cohort.name,cohort_sha256=ch,root_seed=root_seed,split_seed=fseed,folds=[dict(fold=i,validation_ids=list(v),train_ids=sorted(set(names)-set(v)),fit_seed=roots[i]) for i,v in enumerate(fs)])


def source_fold_fit(x,t,e,names,xval,val_names,gene_ids,spec,mapping_sha256,seed):
    """Single independent source refit. No validation outcomes or target data."""
    names=ids(names);val_names=ids(val_names);require(not set(names)&set(val_names),'HOLD_SOURCE_CV_OVERLAP')
    require(len(xval)==len(val_names),'HOLD_SOURCE_CV_SHAPE')
    s=fit_source(x,t,e,names,gene_ids,spec,mapping_sha256,seed)
    def predict(q):return mlp_score(s.transform.transform(q,gene_ids),s.weights,s.transform.inactive).tolist()
    return dict(fit_sha256=s.sha256,transform_sha256=s.transform.sha256,train_ids=list(names),validation_ids=list(val_names),fit_seed=seed,
        predictions=predict(xval),apparent=predict(x),diagnostics=s.training_diagnostics,inactive_pathways=s.transform.report()['inactive_pathways'])


def capture_source(cohort,bound,x,t,e,row_ids,gene_ids,plan,expected_plan_sha):
    names=ids(row_ids); x=matrix(x,len(gene_ids)); t,e=outcomes(t,e); ch=validate_source_binding(cohort,names,e);s=bound.fitted
    require(len(x)==len(t)==len(names) and bound.name==cohort.name and bound.kind=='OBSERVED' and bound.cohort_hash==ch and s.sha256==bound.fitted_hash,'HOLD_SOURCE_CV_PARENT')
    require(json_hash(names)==s.transform.train_ids_sha256 and array_hash(x)==s.transform.train_x_sha256 and json_hash({'t':array_hash(t),'e':array_hash(e)})==s.training_outcome_sha256,'HOLD_SOURCE_CV_INPUT_BINDING')
    require(json_hash(plan)==expected_plan_sha and plan==source_plan(cohort,names,e,plan['root_seed']),'HOLD_SOURCE_CV_PLAN')
    require(s.seed not in {f['fit_seed'] for f in plan['folds']},'HOLD_SOURCE_CV_SEED_COLLISION')
    idx={n:i for i,n in enumerate(names)}; folds=[]
    for f in plan['folds']:
        tr=[idx[n] for n in f['train_ids']];va=[idx[n] for n in f['validation_ids']]
        try:
            require(e[tr].sum()>0 and e[va].sum()>0,'HOLD_SOURCE_CV_EVENTS')
            q=source_fold_fit(x[tr],t[tr],e[tr],f['train_ids'],x[va],f['validation_ids'],gene_ids,s.transform.spec,s.transform.mapping_sha256,f['fit_seed']);folds.append(dict(q,fold=f['fold'],status='CAPTURED'))
        except Hold as exc:
            # Explicit known failure, no seed replacement. Other errors abort.
            folds.append(dict(f,status='UNAVAILABLE',reason=str(exc)))
    require(s.sha256==bound.fitted_hash,'HOLD_SOURCE_CV_PARENT_CHANGED')
    return dict(scope='R04_SOURCE_ONLY_PREDICTIONS',cohort=cohort.name,cohort_sha256=ch,parent_source_sha256=s.sha256,plan=plan,plan_sha256=expected_plan_sha,
        outcome_sha256=outcome_digest({n:(float(t[i]),int(e[i])) for i,n in enumerate(names)}),full_ids=list(names),full_apparent=mlp_score(s.transform.transform(x,gene_ids),s.weights,s.transform.inactive).tolist(),folds=folds,scientific_metrics_computed=False)


def validate_source_receipt(d,expected_plan_sha,expected_parent_sha,expected_cohort_sha):
    require(d['scope']=='R04_SOURCE_ONLY_PREDICTIONS' and d['scientific_metrics_computed'] is False and d['parent_source_sha256']==expected_parent_sha and d['cohort_sha256']==expected_cohort_sha,'HOLD_SOURCE_DIAG_PARENT')
    plan=d['plan'];require(json_hash(plan)==d['plan_sha256']==expected_plan_sha and plan['cohort']==d['cohort'] and plan['cohort_sha256']==d['cohort_sha256'],'HOLD_SOURCE_CV_PLAN')
    names=ids(d['full_ids']); seen=set(); _pred({M0:d['full_apparent']},len(names),(M0,)); require(len(plan['folds'])==len(d['folds'])==5,'HOLD_SOURCE_CV_ROSTER')
    for i,(p,f) in enumerate(zip(plan['folds'],d['folds'])):
        require(p['fold']==f['fold']==i and all(p[k]==f[k] for k in ('train_ids','validation_ids','fit_seed')),'HOLD_SOURCE_CV_FOLD_BINDING')
        tr,va=map(ids,(f['train_ids'],f['validation_ids']));require(tr and va and not set(tr)&set(va) and set(tr+va)==set(names) and not seen&set(va),'HOLD_SOURCE_CV_PARTITION');seen.update(va)
        if f['status']=='CAPTURED':
            require(valid_hash(f['fit_sha256']) and valid_hash(f['transform_sha256']),'HOLD_SOURCE_CV_FIT');_pred({M0:f['predictions']},len(va),(M0,));_pred({M0:f['apparent']},len(tr),(M0,))
        else:require(f['status']=='UNAVAILABLE' and isinstance(f['reason'],str) and f['reason'] and 'predictions' not in f,'HOLD_SOURCE_CV_FAILURE')
    require(seen==set(names),'HOLD_SOURCE_CV_PARTITION');return d


def publish_source(path,d,*,expected_plan_sha,expected_parent_sha,expected_cohort_sha):
    validate_source_receipt(d,expected_plan_sha,expected_parent_sha,expected_cohort_sha);write_new(path,d);return sha(path)


def evaluate_source(path,expected_sha,*,expected_plan_sha,expected_parent_sha,expected_cohort_sha,outcomes_by_id,min_pairs,min_events):
    official_api();require(sha(path)==expected_sha,'HOLD_SOURCE_DIAG_DIGEST');d=validate_source_receipt(read(path),expected_plan_sha,expected_parent_sha,expected_cohort_sha)
    require(outcome_digest(outcomes_by_id)==d['outcome_sha256'] and set(outcomes_by_id)==set(d['full_ids']),'HOLD_SOURCE_DIAG_OUTCOMES')
    def score(ref,n,p):
        t,e=_rows(outcomes_by_id,n);a,b=_rows(outcomes_by_id,ref);v=score_on_support(hist.evaluation_support(a,b,t,e),a,b,t,e,{M0:p},min_pairs=min_pairs,min_events=min_events);return dict(n=len(n),events=int(e.sum()),censors=int((~e).sum()),uno=v['uno'][M0],support=v['support'])
    full=score(d['full_ids'],d['full_ids'],d['full_apparent']);folds=[]
    for f in d['folds']:
        if f['status']=='UNAVAILABLE':folds.append(dict(fold=f['fold'],status=f['status'],reason=f['reason'],gap=None));continue
        a=score(f['train_ids'],f['train_ids'],f['apparent']);v=score(f['train_ids'],f['validation_ids'],f['predictions']);require(a['support']['tau']==v['support']['tau'],'HOLD_SOURCE_CV_TAU');folds.append(dict(fold=f['fold'],status='CAPTURED',apparent=a,heldout=v,gap=a['uno']-v['uno'] if None not in (a['uno'],v['uno']) else None))
    valid=[f['heldout']['uno'] for f in folds if f['status']=='CAPTURED' and f['heldout']['uno'] is not None]
    return dict(cohort=d['cohort'],full_apparent=full,folds=folds,planned_folds=5,supported_folds=len(valid),heldout_mean_complete=float(np.mean(valid)) if len(valid)==5 else None,heldout_mean_available=float(np.mean(valid)) if valid else None,source_selection_permitted=False)


def stability_from_locked_inner(path,expected_sha,directory,parent_sha,**bindings):
    """Counts only; not model performance. Keep missing and abstentions distinct.
    One pair/arm/null/budget at a time; repeated folds are not independent.
    """
    require(sha(path)==expected_sha,'HOLD_INNER_DIGEST');d=read(path);require(d['scope']=='R04_INNER_DIAGNOSTIC_PREDICTIONS_ONLY' and d['parent_lock_sha256']==parent_sha and d['bindings']==bindings and d['scientific_metrics_computed'] is False,'HOLD_INNER_LOCK')
    plan,records=_parents(directory,parent_sha,bindings);by={r['task_id']:r for r in d['records']};require(len(by)==len(d['records']) and set(by)==set(plan),'HOLD_INNER_ROSTER')
    groups={}
    for k,t in plan.items():
        a=validate_inner(t,records[k],by[k]);key=(t['target'],tuple(t['sources']),t['arm'],t['null_id'],t['budget']);g=groups.setdefault(key,{'planned':0,'lambda':Counter(),'forced':Counter(),'action':Counter(),'outer_gate_reason':Counter(),'inner_action':Counter(),'inner_gate_reason':Counter(),'inner_sign_agree':0,'inner_sign_comparable':0,'informative_inner_sign_agree':0,'informative_inner_sign_comparable':0})
        g['planned']+=1;gate=records[k]['gate'];g['forced'][gate['forced'] if gate else 'UNKNOWN']+=1;g['action'][gate['action'] if gate else 'UNKNOWN']+=1
        g['outer_gate_reason'][gate.get('reason','UNKNOWN') if gate else 'UNKNOWN']+=1
        g['lambda'][str(a['lambda_selected']) if a['status']=='CAPTURED' else 'UNKNOWN']+=1
        if a['status']=='CAPTURED':
            for f in a['folds']:
                ig=f['gate'];g['inner_action'][ig['action']]+=1;g['inner_gate_reason'][ig.get('reason','UNKNOWN')]+=1
                if gate:
                    g['inner_sign_comparable']+=1;g['inner_sign_agree']+=int(gate['forced']==ig['forced'])
                    if all(v.get('reason') not in (None,'UNINFORMATIVE') for v in (gate,ig)):
                        g['informative_inner_sign_comparable']+=1;g['informative_inner_sign_agree']+=int(gate['forced']==ig['forced'])
        else:g['inner_action']['UNKNOWN']+=3;g['inner_gate_reason']['UNKNOWN']+=3
    return [dict(target=k[0],sources=list(k[1]),arm=k[2],null_id=k[3],budget=k[4],**{a:dict(v) if isinstance(v,Counter) else v for a,v in g.items()}) for k,g in sorted(groups.items(),key=lambda q:str(q[0]))]
