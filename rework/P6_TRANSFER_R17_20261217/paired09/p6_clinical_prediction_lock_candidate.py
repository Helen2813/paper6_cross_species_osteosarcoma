"""Candidate prediction-only publication. No learner, evaluator, network or real-data CLI.
Caller must bind a separately approved clinical freeze and environment. Hashes detect
alteration relative to independently retained digests; they are not digital signatures.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib,json,os,tempfile,re
import numpy as np
from p6_clinical_core import require,ids,json_hash,outcomes,BUDGETS

M0='CLIN_M0_TUNED_RIDGE'; MF='CLIN_M0_FIXED_RIDGE'; POS='CLIN_M1_POS'; NEG='CLIN_M1_NEG'; SIGN='CLIN_M1_TRAIN_SIGN'; GATE='CLIN_M1_CONFIDENCE_GATE'
METHODS=(M0,MF,POS,NEG,SIGN,GATE)
HEX=re.compile(r'[0-9a-f]{64}\Z')
def valid_hash(h): return isinstance(h,str) and HEX.fullmatch(h) is not None
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_new(p,obj):
    p=Path(p); data=(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
    fd,name=tempfile.mkstemp(prefix='.pending_',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())
        os.link(name,p)  # never replace an existing result
    finally: Path(name).unlink(missing_ok=True)
def read(p): return json.loads(Path(p).read_text())

def validate_plan(plan):
    require(isinstance(plan,list) and len(plan)>0,'HOLD_EMPTY_TASK_PLAN')
    tasks={}; folds={}; training={}; roots={}; outcomes_by_target={}
    for r in plan:
        require(set(r)=={'task_id','target','sources','arm','null_id','rep','fold','budget','test_ids','pool_ids','budget_ids','outcome_sha256'},'HOLD_TASK_SCHEMA')
        tid=r['task_id']; require(isinstance(tid,str) and bool(re.fullmatch(r'[A-Za-z0-9_-]+',tid)) and len(tid)<=160 and tid not in tasks,'HOLD_TASK_ID')
        require(type(r['rep']) is int and 0<=r['rep']<10 and type(r['fold']) is int and 0<=r['fold']<5 and type(r['budget']) is int and r['budget'] in BUDGETS,'HOLD_TASK_INDEX')
        src=ids(r['sources']); target=ids([r['target']])[0]; require(target not in src and tuple(sorted(src))==src,'HOLD_SELF_OR_NONCANONICAL_SOURCE')
        require((r['arm']=='SINGLE' and len(src)==1 and r['null_id'] is None) or (r['arm']=='ENSEMBLE' and len(src)>=2 and r['null_id'] is None) or (r['arm']=='NULL' and len(src)==1 and type(r['null_id']) is int and 1<=r['null_id']<=20),'HOLD_ARM')
        test,pool,train=map(ids,(r['test_ids'],r['pool_ids'],r['budget_ids']))
        require(test and pool and not set(test)&set(pool) and set(train)<=set(pool),'HOLD_FOLD_ROSTER')
        require(valid_hash(r['outcome_sha256']),'HOLD_OUTCOME_DIGEST')
        require(outcomes_by_target.setdefault(target,r['outcome_sha256'])==r['outcome_sha256'],'HOLD_TARGET_OUTCOME_DRIFT')
        require(roots.setdefault(target,tuple(sorted(test+pool)))==tuple(sorted(test+pool)),'HOLD_COHORT_ROSTER_DRIFT')
        f=(target,r['rep'],r['fold']); key=f+(r['budget'],)
        require(folds.setdefault(f,(test,pool))==(test,pool),'HOLD_COMMON_TEST_POOL_DRIFT')
        require(training.setdefault(key,train)==train,'HOLD_COMMON_BUDGET_DRIFT')
        tasks[tid]=r
    for f in folds:
        old=set()
        for b in BUDGETS:
            if f+(b,) not in training: continue
            q=set(training[f+(b,)])
            if q: require(old<=q,'HOLD_NOT_NESTED_BUDGET'); old=q
    # No duplicate logical task, even under a new arbitrary ID.
    keys=[(r['target'],tuple(r['sources']),r['arm'],r['null_id'],r['rep'],r['fold'],r['budget']) for r in plan]
    require(len(keys)==len(set(keys)),'HOLD_DUPLICATE_LOGICAL_TASK')
    return tasks

def outcome_digest(mapping):
    names=ids(sorted(mapping)); t,e=outcomes([mapping[n][0] for n in names],[mapping[n][1] for n in names]); return json_hash([[n,float(x),int(y)] for n,x,y in zip(names,t,e)])

def validate_record(r,task):
    require(set(r)=={'task_id','test_ids','fit_sha256','predictions','gate','unavailable'},'HOLD_PREDICTION_RECEIPT_SCHEMA')
    require(r['task_id']==task['task_id'] and tuple(r['test_ids'])==tuple(task['test_ids']) and valid_hash(r['fit_sha256']),'HOLD_PREDICTION_IDENTITY')
    p=r['predictions']; missing=r['unavailable']; require(isinstance(p,dict) and isinstance(missing,dict) and not set(p)&set(missing) and set(p)|set(missing)==set(METHODS),'HOLD_METHOD_ROSTER')
    require(all(isinstance(x,str) and bool(x.strip()) for x in missing.values()),'HOLD_MISSING_REASON')
    arrays={k:np.asarray(v,dtype=np.float64) for k,v in p.items()}; require(all(v.shape==(len(task['test_ids']),) and np.isfinite(v).all() for v in arrays.values()),'HOLD_PREDICTION_VALUES')
    g=r['gate']
    if not task['budget_ids']: require(not p and g is None,'HOLD_PREDICTIONS_WITHOUT_BUDGET')
    if g is None: require(GATE not in p,'HOLD_UNKNOWN_GATE_PREDICTION')
    else:
        require(isinstance(g,dict) and g.get('forced') in ('POS','NEG') and g.get('action') in ('POS','NEG','M0') and g['action'] in ('M0',g['forced']),'HOLD_GATE_ROUTING')
        if SIGN in p:
            dep=POS if g['forced']=='POS' else NEG; require(dep in p and np.array_equal(arrays[SIGN],arrays[dep]),'HOLD_SIGN_ROUTING')
        if GATE in p:
            dep=M0 if g['action']=='M0' else POS if g['action']=='POS' else NEG
            require(dep in p and np.array_equal(arrays[GATE],arrays[dep]),'HOLD_GATE_PREDICTION_ROUTING')
    if POS in p and NEG in p: require(np.array_equal(arrays[POS],-arrays[NEG]),'HOLD_SIGN_NEGATION')
    return r

def validate_shared_baselines(tasks, records):
    by={}
    for tid,t in tasks.items():
        r=records[tid]; key=t['target'],t['rep'],t['fold'],t['budget']
        # Shared baselines must be byte-identical as numeric arrays (not just C-index).
        # A source failure must not erase already available target-only predictions.
        v=tuple(None if k not in r['predictions'] else np.asarray(r['predictions'][k],dtype=np.float64).tobytes() for k in (M0,MF))
        require(by.setdefault(key,v)==v,'HOLD_SHARED_BASELINE_PREDICTION_DRIFT')

def publish_lock(directory,plan,records,*,freeze_sha256,fit_environment_sha256):
    """Explicit unavailable receipts are required for every failed task/method.
    Candidate takes the approved task roster as input; it does not invent missing tasks.
    Directory must be new. No test outcome is read or stored.
    """
    tasks=validate_plan(plan); require(valid_hash(freeze_sha256) and valid_hash(fit_environment_sha256),'HOLD_PARENT_BINDING')
    by={r['task_id']:r for r in records}; require(len(by)==len(records) and set(by)==set(tasks),'HOLD_INCOMPLETE_TASK_ROSTER')
    for tid in tasks: validate_record(by[tid],tasks[tid])
    validate_shared_baselines(tasks,by)
    d=Path(directory); d.mkdir(parents=False,exist_ok=False)
    write_new(d/'TASK_PLAN.json',plan)
    receipts={}
    for tid in sorted(tasks):
        path=d/(tid+'.json'); write_new(path,by[tid]); receipts[tid]=sha(path)
    lock={'scope':'CANDIDATE_PREDICTIONS_ONLY','freeze_sha256':freeze_sha256,'fit_environment_sha256':fit_environment_sha256,'plan_sha256':sha(d/'TASK_PLAN.json'),'receipts':receipts,'scientific_metrics_computed':False,'utc':datetime.now(timezone.utc).isoformat()}
    write_new(d/'PREDICTION_LOCK.json',lock)
    return sha(d/'PREDICTION_LOCK.json')

def verify_lock(directory,expected_sha256,*,expected_freeze_sha256,expected_fit_environment_sha256,expected_plan_sha256):
    d=Path(directory); require(valid_hash(expected_sha256) and sha(d/'PREDICTION_LOCK.json')==expected_sha256,'HOLD_LOCK_DIGEST')
    l=read(d/'PREDICTION_LOCK.json'); require(l['scope']=='CANDIDATE_PREDICTIONS_ONLY' and l['scientific_metrics_computed'] is False,'HOLD_LOCK_SCOPE')
    require(l['freeze_sha256']==expected_freeze_sha256 and l['fit_environment_sha256']==expected_fit_environment_sha256,'HOLD_LOCK_PARENT')
    require(sha(d/'TASK_PLAN.json')==l['plan_sha256']==expected_plan_sha256,'HOLD_LOCK_PLAN')
    plan=validate_plan(read(d/'TASK_PLAN.json')); require(set(plan)==set(l['receipts']),'HOLD_LOCK_ROSTER')
    require({p.name for p in d.iterdir()}=={'TASK_PLAN.json','PREDICTION_LOCK.json'}|{t+'.json' for t in plan},'HOLD_LOCK_FILE_INVENTORY')
    records={}
    for tid in plan:
        path=d/(tid+'.json'); require(sha(path)==l['receipts'][tid],'HOLD_RECEIPT_DIGEST'); records[tid]=validate_record(read(path),plan[tid])
    validate_shared_baselines(plan,records)
    return l,plan
