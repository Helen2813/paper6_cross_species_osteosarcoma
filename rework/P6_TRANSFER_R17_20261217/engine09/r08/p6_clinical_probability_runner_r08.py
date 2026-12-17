#!/usr/bin/env python3
"""Synthetic R07 -> additive R08 probability receipts. No real clinical data interface.
Capture may follow partial R07 predictions; evaluation requires BOTH complete master
locks, externally retained SHA-256, and the official 0.23.1 reference. Never writes R07.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[k]='1'
import argparse,fcntl,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(HERE),str(HERE/'r07')]
import torch
import p6_clinical_full_synthetic_runner_r07 as R
import p6_clinical_probability_r08 as P
import p6_clinical_prediction_lock_candidate as L
import p6_clinical_core as c
import p6_clinical_synthetic_runner_r05 as S
import p6_clinical_generalization_candidate as G
import P6_06B_SIM_EVAL_CONTRACT_r01 as H

SCOPE='R08_SYNTHETIC_PROBABILITY_SIDECAR_CANDIDATE'

def parent(root):
    f=L.read(root/'FREEZE.json');c.require(f['scope']==R.SCOPE and f['clinical_authorization'] is False,'HOLD_R08_SYNTHETIC_PARENT_ONLY')
    w=R.world(f['target'],f['regime']);c.require(c.json_hash(f)==c.json_hash(R.make_manifest(f['target'],f['regime'],w,f['fit_environment'])),'HOLD_R08_PARENT_FREEZE');return f,w

def binding(root,f,w):
    return dict(scope=SCOPE,parent_freeze_sha256=L.sha(root/'FREEZE.json'),parent_bank_sha256=L.sha(root/'SOURCE_BANK/BANK.json'),expected_blocks=sorted(f['blocks']),code={p.name:L.sha(p) for p in sorted((HERE/'r08').glob('p6_*.py'))},policy=P.POLICY,environment=R.environment(),clinical_authorization=False)

def extract(root,w,k,a):
    d=root/'blocks'/k;ph=a['prediction_lock_sha256'];plan,records=G._parents(d/'locked',ph,a['bindings']);dg=L.read(d/'GENERALIZATION.json');c.require(L.sha(d/'GENERALIZATION.json')==a['generalization_sha256'],'HOLD_R08_DIAG_FILE');by=G._validate_all(plan,records,dg['records']);t=w[0];om=S.outcomes(t);first=next(iter(plan.values()));pool={n:om[n] for n in first['pool_ids']};b={n:om[n] for n in first['budget_ids']};grid=P.grid_for_pool(first['pool_ids'],pool)
    c.require(all(x['pool_ids']==first['pool_ids'] and x['budget_ids']==first['budget_ids'] for x in plan.values()),'HOLD_R08_SHARED_GRID');return d,plan,records,by,grid,b,om

def block_capture(root,w,k,a):
    d,plan,records,by,grid,b,_=extract(root,w,k,a)
    return dict(scope=SCOPE,block=k,parent_block_sha256=L.sha(d/'BLOCK.json'),parent_prediction_lock_sha256=a['prediction_lock_sha256'],parent_generalization_sha256=a['generalization_sha256'],grid=grid,records={tid:P.capture(t,records[tid],by[tid],b,grid) for tid,t in sorted(plan.items())},scientific_metrics_computed=False)

def validate_block(root,w,k,a,q):
    c.require(q==block_capture(root,w,k,a),'HOLD_R08_BLOCK_REPLAY');return q

def master(out,root,f,receipts):
    c.require(set(receipts)==set(f['blocks']),'HOLD_R08_INCOMPLETE_PARENT');p=root/'MASTER_PREDICTION_LOCK.json';c.require(L.read(p)==R.make_master(root,f,receipts),'HOLD_R08_PARENT_MASTER');files={x.stem:x for x in (out/'blocks').glob('*.json')};c.require(set(files)==set(receipts),'HOLD_R08_INCOMPLETE_PROBABILITIES');return dict(scope=SCOPE,binding_sha256=L.sha(out/'BINDING.json'),parent_master_sha256=L.sha(p),blocks={k:L.sha(v) for k,v in sorted(files.items())},scientific_metrics_computed=False,clinical_authorization=False)

def evaluate_block(root,w,k,a,q):
    # This function is internal. CLI calls only after full master verification.
    d,plan,records,by,grid,b,om=extract(root,w,k,a);ret=[]
    for tid,t in sorted(plan.items()):
        r=q['records'][tid];first=dict(task_id=tid,target=t['target'],sources=t['sources'],arm=t['arm'],null_id=t['null_id'],rep=t['rep'],fold=t['fold'],budget=t['budget']);out={}
        refs={'PRIMARY_POOL':t['pool_ids'],'SENS_FULL_COHORT':sorted(om),'SENS_BUDGET':t['budget_ids']}
        tt,te=H.survival([om[n][0] for n in t['test_ids']],[om[n][1] for n in t['test_ids']]);
        for scheme,names in refs.items():
            z={};out[scheme]=z
            for m,p in r['methods'].items():
                if p['status']!='CAPTURED':z[m]=P.unavailable(p['reason']);continue
                if len(names)<2:z[m]=P.unavailable('REFERENCE_UNAVAILABLE');continue
                times=grid['times'];probs=P.reconstruct(p,len(tt),len(times));rt,re=H.survival([om[n][0] for n in names],[om[n][1] for n in names]);z[m]=P.reference_brier(rt,re,tt,te,times,probs)
        ret.append(dict(first,weights=out))
    return ret

def run(root,out,phase,max_new,expected_parent,expected_prob):
    c.require(root!=out and root not in out.parents and out not in root.parents,'HOLD_R08_SEPARATE_OUTPUT');f,w=parent(root);full,receipts=R.verify_all(root,f,w)
    c.require(receipts,'HOLD_R08_NO_PARENT_BLOCKS');bind=binding(root,f,w)
    if not out.exists():
        c.require(phase=='capture','HOLD_R08_NO_RUN');out.mkdir(parents=True);(out/'blocks').mkdir();L.write_new(out/'BINDING.json',bind)
    # Current candidate verifies/captures/evaluates only in same environment.
    c.require(c.json_hash(L.read(out/'BINDING.json'))==c.json_hash(bind),'HOLD_R08_BINDING')
    with (out/'.RUN_MUTEX').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);old={x.stem:x for x in (out/'blocks').glob('*.json')};c.require(set(old)<=set(receipts),'HOLD_R08_UNKNOWN_BLOCK')
        for k,p in sorted(old.items()):validate_block(root,w,k,receipts[k],L.read(p))
        count=0
        if phase=='capture':
            for k,a in sorted(receipts.items()):
                if k in old:continue
                if max_new is not None and count>=max_new:break
                q=block_capture(root,w,k,a);p=out/'blocks'/(k+'.json');L.write_new(p,q);validate_block(root,w,k,a,L.read(p));old[k]=p;count+=1;print('R08_CAPTURED',k,len(q['records']),flush=True)
            if full and set(old)==set(receipts):R.write_or_match(out/'MASTER_PROBABILITY_LOCK.json',master(out,root,f,receipts));print('R08_MASTER_SHA256',L.sha(out/'MASTER_PROBABILITY_LOCK.json'),flush=True)
        if phase=='evaluate':
            c.require(full and set(old)==set(receipts),'HOLD_R08_INCOMPLETE_MASTER');m=out/'MASTER_PROBABILITY_LOCK.json';c.require(L.valid_hash(expected_parent) and L.valid_hash(expected_prob) and L.sha(m)==expected_prob and L.read(m)==master(out,root,f,receipts) and L.read(m)['parent_master_sha256']==expected_parent,'HOLD_R08_MASTER_BINDING');P.brier_api()
            ev=out/'evaluation';ev.mkdir(exist_ok=False);L.write_new(ev/'BINDING.json',dict(parent=expected_parent,probability=expected_prob,policy=P.POLICY))
            for k,a in sorted(receipts.items()):L.write_new(ev/(k+'.json'),dict(master_sha256=expected_prob,records=evaluate_block(root,w,k,a,L.read(old[k]))))
            L.write_new(ev/'COMPLETE.json',dict(master_sha256=expected_prob,files={p.name:L.sha(p) for p in sorted(ev.glob('*.json'))},clinical_authorization=False))
        print('R08_STATUS',len(old),'/',len(f['blocks']),'PARENT_AVAILABLE',len(receipts),'NEW',count,'METRICS',phase=='evaluate',flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--parent',required=True,type=Path);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--phase',choices=['capture','verify','evaluate'],default='capture');ap.add_argument('--max-new-blocks',type=int);ap.add_argument('--expected-parent-master');ap.add_argument('--expected-probability-master');a=ap.parse_args();c.require(a.max_new_blocks is None or a.phase=='capture' and a.max_new_blocks>=1,'HOLD_R08_MAX_BLOCKS');torch.set_num_threads(1);torch.set_num_interop_threads(1);run(a.parent.resolve(),a.output.resolve(),a.phase,a.max_new_blocks,a.expected_parent_master,a.expected_probability_master)
if __name__=='__main__':main()
