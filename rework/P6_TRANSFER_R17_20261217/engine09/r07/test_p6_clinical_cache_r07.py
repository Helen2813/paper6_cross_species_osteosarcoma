"""Actual and synthetic equivalence/negative tests for R07. No clinical data."""
import copy, os, sys, tempfile, shutil, unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE))
import p6_clinical_full_synthetic_runner_r07 as R
import p6_clinical_full_synthetic_runner_r06 as Old
import p6_clinical_inner_cache_r07 as C
import p6_clinical_inner_source_candidate as I
import p6_clinical_core as c
import p6_clinical_prediction_lock_candidate as L
import p6_clinical_candidate_workflow as w
import test_p6_clinical_r06 as syn

class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        syn.ModelTests.setUpClass();a=syn.ModelTests;cls.a=a;cls.d=a.transfer
        x,t,e,n=a.target_data;ix={v:i for i,v in enumerate(n)};cls.names=a.row['training'];b=[ix[v] for v in cls.names];v=[ix[v] for v in a.row['test']];cls.x=x[b];cls.t=t[b];cls.e=e[b];cls.xt=x[v]
        cls.task=dict(task_id='ARTIFICIAL',target=a.tar.name,sources=[a.src.name],arm='SINGLE',null_id=None,rep=0,fold=0,budget=10,test_ids=list(a.row['test']),pool_ids=list(a.row['pool']),budget_ids=list(cls.names),outcome_sha256=L.outcome_digest({v:(float(t[i]),int(e[i])) for i,v in enumerate(n)}))
        cls.record=dict(task_id=cls.task['task_id'],test_ids=cls.task['test_ids'],fit_sha256=cls.d.sha256,predictions={m:v.tolist() for m,v in cls.d.predict(cls.xt,syn.GENES).items()},gate=copy.deepcopy(cls.d.gate),unavailable={})
        cls.q=cls.prep();cls.expected=I.capture_inner(cls.task,cls.record,cls.d,a.tar,a.reg,cls.x,cls.t,cls.e,cls.names,syn.GENES)
    @classmethod
    def prep(cls,x=None,t=None,e=None):
        return C.prepare(cls.task,cls.d.baseline,cls.a.tar,cls.a.reg,cls.x if x is None else x,cls.t if t is None else t,cls.e if e is None else e,cls.names,syn.GENES)
    def test_01_exact_legacy_record(self):
        self.assertEqual(c.json_hash(C.capture(self.task,self.record,self.d,self.q)),c.json_hash(self.expected))
    def test_02_six_ridge_fits_then_no_refit(self):
        count=[];orig=C.Breslow.fit_ridge
        def wrap(obj,lam):count.append(lam);return orig(obj,lam)
        with patch.object(C.Breslow,'fit_ridge',wrap):
            q=self.prep();self.assertEqual(len(count),6)
            for _ in range(3):self.assertEqual(C.capture(self.task,self.record,self.d,q),self.expected)
            self.assertEqual(len(count),6)
    def test_03_mutated_training_X_rejected(self):
        x=self.x.copy();x[0,0]+=10
        with self.assertRaisesRegex(c.Hold,'HOLD_INNER_BUDGET_BINDING'):self.prep(x=x)
    def test_04_mutated_training_time_rejected(self):
        t=self.t.copy();t[0]+=10
        with self.assertRaisesRegex(c.Hold,'HOLD_INNER_BUDGET_BINDING'):self.prep(t=t)
    def test_05_other_block_rejected(self):
        for field,v in [('fold',1),('budget',20),('rep',1),('target','OTHER')]:
            task=dict(self.task,**{field:v})
            with self.assertRaisesRegex(c.Hold,'HOLD_R07_CACHE_BLOCK_BINDING'):C.capture(task,self.record,self.d,self.q)
    def test_06_mutated_cache_rejected(self):
        f=self.q.folds[0];z=f.z.copy();z[0,0]+=1
        q=replace(self.q,folds=(replace(f,z=z),)+self.q.folds[1:])
        with self.assertRaisesRegex(c.Hold,'HOLD_R07_CACHE_CHANGED'):C.capture(self.task,self.record,self.d,q)
    def test_07_outer_outcome_digest_does_not_affect_learner(self):
        task=dict(self.task,outcome_sha256='0'*64)
        self.assertEqual(C.capture(task,self.record,self.d,self.q),self.expected)
    def test_08_source_gate_binding_rejected(self):
        task=dict(self.task,sources=['OTHER'])
        with self.assertRaisesRegex(c.Hold,'HOLD_INNER_ARM_BINDING'):C.capture(task,self.record,self.d,self.q)
    def test_09_no_mutable_result_alias(self):
        a=C.capture(self.task,self.record,self.d,self.q);a['folds'][0]['diagnostics'][0]['objective']=-999;a['folds'][0]['predictions'][L.M0][0]=999
        self.assertEqual(C.capture(self.task,self.record,self.d,self.q),self.expected)
        self.assertTrue(all(not a.flags.writeable for f in self.q.folds for a in (f.z,f.zv,f.t,f.e,f.beta,f.fixed,f.p0,f.pf)))

class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old=ROOT/'R06_PILOT_PAN1_R2';cls.new=ROOT/'R07_PILOT_PAN1_R2';cls.W=R.world('PAN1','R2');cls.F=L.read(cls.new/'FREEZE.json')
    def test_10_complete_record_equivalence_two_blocks(self):
        self.assertEqual(self.F['environment_sha256'],L.read(self.old/'FREEZE.json')['environment_sha256'])
        count=0
        for b in ('R00_F00_B010','R00_F00_B020'):
            a=self.old/'blocks'/b;d=self.new/'blocks'/b
            self.assertEqual((a/'locked/TASK_PLAN.json').read_bytes(),(d/'locked/TASK_PLAN.json').read_bytes())
            for task in L.read(a/'locked/TASK_PLAN.json'):
                f=task['task_id']+'.json';self.assertEqual((a/'locked'/f).read_bytes(),(d/'locked'/f).read_bytes());count+=1
            for f in ('INNER.json','GENERALIZATION.json'):
                self.assertEqual(c.json_hash(L.read(a/f)['records']),c.json_hash(L.read(d/f)['records']))
        self.assertEqual(count,128)
        self.assertEqual(L.read(self.old/'SOURCE_BANK/BANK.json')['models'],L.read(self.new/'SOURCE_BANK/BANK.json')['models'])
    def test_11_verify_and_no_partial_evaluation(self):
        self.assertEqual(c.json_hash(self.F),c.json_hash(R.make_manifest('PAN1','R2',self.W,self.F['fit_environment'])))
        complete,rows=R.verify_all(self.new,self.F,self.W);self.assertFalse(complete);self.assertEqual(len(rows),2)
        self.assertEqual(sum(v['inner_captured'] for v in rows.values()),128)
        with self.assertRaisesRegex(c.Hold,'HOLD_INCOMPLETE_MASTER_ROSTER'):R.evaluate(self.new,self.F,self.W,'0'*64)
        self.assertFalse((self.new/'evaluation').exists())
    def test_12_old_code_binding_unchanged(self):
        self.assertEqual(Old.code_binding(),L.read(self.old/'FREEZE.json')['code'])
    def test_13_explicit_infeasible_budget_no_fit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'copy';shutil.copytree(self.new,root);r=next(x for x in self.W[-1]['rows'] if x['rep']==x['fold']==0 and x['budget']==150);bank=R.verify_bank(root,self.F,self.W)
            with patch.object(C,'prepare',side_effect=AssertionError('must not prepare')):
                R.block_fit(root,self.F,self.W,r,{},bank)
            a=R.verify_block(root,self.F,self.W,r);self.assertEqual((a['planned'],a['complete_predictions'],a['inner_captured']),(64,0,0));self.assertEqual(a['baseline_failure'],'HOLD_ALLOCATION_ALL_FOLDS')
    def test_14_cache_tamper_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'copy';shutil.copytree(self.new,root);p=root/'blocks/R00_F00_B010/INNER.json';p.write_bytes(p.read_bytes()+b' ')
            with self.assertRaisesRegex(c.Hold,'HOLD_BLOCK_DIAGNOSTIC_HASH'):R.verify_all(root,self.F,self.W)

if __name__=='__main__':unittest.main()
