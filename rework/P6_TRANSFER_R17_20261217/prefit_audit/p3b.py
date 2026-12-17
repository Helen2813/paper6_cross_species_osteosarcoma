"""Synthetic-only secondary reader. Retain original R09 summaries and locks."""
from pathlib import Path
import json,sys,hashlib,itertools
import p6_clinical_aggregate_candidate as A
from p6_clinical_core import json_hash, require
from p6_clinical_prediction_lock_candidate import sha,read,write_new
REG=('R0','R2','R4','R5')
POOLS=[['PAN'+str(i) for i in range(1,5)],['OV'+str(i) for i in range(1,6)]]
SRC={t:sorted(set(g)-{t}) for g in POOLS for t in g}
GRID=set(itertools.product(range(10),range(5),(10,40)))

def pair(rows):
    require(len(rows)==100 and {(r['rep'],r['fold'],r['budget']) for r in rows}==GRID,'HOLD_GRID')
    require(all(r['arm']=='SINGLE' and r['null_id'] is None and len(r['sources'])==1 and r['sources'][0] in SRC[r['target']] for r in rows),'HOLD_PAIR')
    old=A.aggregate_pair(rows)
    a,b=({(r['rep'],r['fold']):A.derive(r) for r in rows if r['budget']==budget} for budget in (10,40))
    rr=A.complete_reps(a,b,('J',))
    common=[k for k in sorted(a) if None not in (a[k]['J'],b[k]['J'])]
    def delta(keys):
        return A.mean([b[k]['J']-a[k]['J'] for k in keys])
    changes=[delta([(i,j) for j in range(5)]) for i in rr]
    d=A.mean(changes) if len(rr)>=8 else None
    bounds=old['P3b_full_planned_change_bounds']
    old['P3b_R09']=old['P3b']
    old['P3b']=dict(complete_repetitions=rr,rep_delta=dict(zip(rr,changes)),common_folds=len(common),
        paired_available_delta=delta(common),strict_direction_for_target_aggregation=d,
        status='EVALUABLE' if d is not None else 'NOT_EVALUABLE',
        bounds_include_zero=bounds[0]<=0<=bounds[1],
        abstentions_without_U=[sum(x['A']==0 and x['U'] is None for x in m.values()) for m in (a,b)],
        missing_fallback_on_abstention=[sum(x['A']==0 and x['U_gate'] is None for x in m.values()) for m in (a,b)])
    old['P3b_role']='DRAFT_SYNTHETIC_POLICY_ONLY'
    return old

def target(t,by_source):
    require(set(by_source)==set(SRC[t]),'HOLD_POOL')
    summaries={}
    for s,rows in by_source.items():
        require(all(r['target']==t and r['sources']==[s] for r in rows),'HOLD_SOURCE')
        summaries[s]=pair(rows)
    out=A.strict_target_summary(summaries,SRC[t])
    out['P3b_R09']=A.strict_target_summary({s:dict(x,P3b=x['P3b_R09']) for s,x in summaries.items()},SRC[t])['P3b']
    out['bounds']=[A.mean([x['P3b_full_planned_change_bounds'][j] for x in summaries.values()]) for j in (0,1)]
    return dict(summary=out,pairs=summaries)

def verified_inputs(t,g,entry):
    # Run native R09 verify first. Check archived input chain against an external master hash.
    d=Path(entry['evaluation'])
    def load(p,h):
        data=p.read_bytes()
        require(hashlib.sha256(data).hexdigest()==h,'HOLD_HASH '+p.name)
        return json.loads(data)
    m=load(d/'MASTER_EVALUATION_LOCK.json',entry['sha256'])
    require(m['scope']=='R09_SYNTHETIC_RESUMABLE_EVALUATION_CANDIDATE' and m['status']=='COMPLETE_SYNTHETIC_EVALUATION' and m['clinical_authorization'] is False,'HOLD_MASTER')
    b=load(d/'EVAL_BINDING.json',m['binding_sha256'])
    f=load(Path(entry['freeze']),b['freeze_sha256'])
    require((f['target'],f['regime'])==(t,g) and f['clinical_authorization'] is False and b['clinical_authorization'] is False,'HOLD_WORLD')
    require(load(d/'SUMMARY.json',m['summary_sha256'])['synthetic_only'] is True,'HOLD_SCOPE')
    require(set(b['slots'])==set(m['receipts'])=={'block_'+k for k in f['blocks']}|{'source_'+s for s in SRC[t]} and len(f['blocks'])==250,'HOLD_SLOTS')
    out={s:[] for s in SRC[t]}
    for k,slot in b['slots'].items():
        require(Path(k).name==k,'HOLD_PATH')
        p=d/'checkpoints'/k
        rc=load(p/'RECEIPT.json',m['receipts'][k])
        require(rc['binding_sha256']==m['binding_sha256'] and rc['slot']==k and rc['slot_binding_sha256']==json_hash(slot),'HOLD_RECEIPT')
        q=load(p/'RESULT.json',rc['result_sha256'])
        if k.startswith('source_'):continue
        require(sorted(r['task_id'] for r in q['metrics'])==slot['task_ids'],'HOLD_TASKS')
        for r in q['metrics']:
            if r['arm']!='SINGLE' or r['budget'] not in (10,40):continue
            require(k=='block_R%02d_F%02d_B%03d'%(r['rep'],r['fold'],r['budget']),'HOLD_BLOCK')
            out[r['sources'][0]].append({**{key:r[key] for key in ('target','sources','arm','null_id','rep','fold','budget','gate_action')},'weights':{'PRIMARY_POOL':{'uno':r['weights']['PRIMARY_POOL']['uno']}}})
    return out

def analyze(g,entries):
    require(g in REG and set(entries)==set(SRC),'HOLD_TARGETS')
    results={t:target(t,verified_inputs(t,g,entries[t])) for t in SRC}
    counts={name:A.direction_rule({t:x['summary'][name]['strict'] for t,x in results.items()},sorted(SRC),primary=False) for name in ('P1','P2','P3a','P3b_R09','P3b')}
    return dict(regime=g,synthetic_only=True,clinical_authorization=False,counts=counts,targets=results,masters={t:v['sha256'] for t,v in entries.items()})
if __name__=='__main__':
    g,manifest,output=sys.argv[1:]
    write_new(output,analyze(g,read(manifest)))
