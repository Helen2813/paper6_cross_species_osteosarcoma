"""R06 integration/contract checks; the optional PILOT fixture contains only generated data."""
import os, shutil, tempfile, unittest
from pathlib import Path
import p6_clinical_full_synthetic_runner_r06 as R
import p6_clinical_core as c
import p6_clinical_prediction_lock_candidate as L

class R06Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.W=R.world('PAN1','R2'); cls.T,cls.sp,cls.mp,cls.src,cls.cs,cls.clear,cls.reg=cls.W
        cls.F=R.make_manifest('PAN1','R2',cls.W,R.environment())
        path=os.environ.get('P6_R06_SYNTHETIC_PILOT');cls.pilot=Path(path) if path else None
    def test_registry_full_all_five_budgets(self):
        self.assertEqual(len(self.F['blocks']),250);self.assertEqual(self.F['planned_tasks'],16000)
        self.assertEqual(sum(v['allocation'] for v in self.F['blocks'].values()),200)
        for row in self.reg['rows']:
            pp=R.plan_for(self.T,self.src,self.reg,row,self.F['target_outcome_sha256']); self.assertEqual(len(L.validate_plan(pp)),64)
            self.assertEqual(sum(p['arm']=='NULL' for p in pp),60)
            self.assertEqual(c.json_hash(pp),self.F['blocks'][R.bid(row)]['plan_hash'])
    def test_all_nine_target_planned_slots(self):
        n=0; nulls=0; single=0
        for target,disease,_,_ in R.S.COUNTS:
            src=[s[0] for s in R.S.COUNTS if s[1]==disease and s[0]!=target]
            a=R.arms(src);n+=250*len(a);nulls+=250*sum(x[0]=='NULL' for x in a);single+=250*sum(x[0]=='SINGLE' for x in a)
        self.assertEqual((n,nulls,single),(170250,160000,8000))
    def test_unique_seeds(self):
        allseeds=[]
        for n in self.src:
            s=R.source_seeds('PAN1',n);allseeds.extend([s['init'],s['cv'],*s['null']])
        self.assertEqual(len(set(allseeds)),len(allseeds))
    def test_incomplete_and_extra_roster(self):
        self.assertFalse(R.complete_roster(['a','b'],['a'])); self.assertTrue(R.complete_roster(['a','b'],['b','a']))
        with self.assertRaises(c.Hold): R.complete_roster(['a','b'],['c'])
    def test_binding_failure_not_model_failure(self):
        self.assertEqual(R.fail_reason(c.Hold('HOLD_RIDGE_SOLVER:x')),'HOLD_RIDGE_SOLVER:x')
        with self.assertRaises(c.Hold):R.fail_reason(c.Hold('HOLD_BOUND_SOURCE_CHANGED'))
    def test_atomic_interrupted_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            def bad(q):L.write_new(q/'partial.json',{});raise RuntimeError('simulated interruption')
            with self.assertRaises(RuntimeError):R.atomic_dir(p,'block',bad)
            self.assertFalse((p/'block').exists());self.assertEqual(len(list(p.glob('.pending_block_*'))),1)
            R.atomic_dir(p,'block',lambda q:L.write_new(q/'ok.json',{}))
            with self.assertRaises(c.Hold):R.atomic_dir(p,'block',lambda q:None)
    def copy_pilot(self,p):
        if self.pilot is None:self.skipTest('actual synthetic integration fixture not supplied')
        root=Path(p)/'copy';shutil.copytree(self.pilot,root);return root,L.read(root/'FREEZE.json')
    def test_existing_two_blocks_and_source_models(self):
        if self.pilot is None:self.skipTest('actual synthetic integration fixture not supplied')
        F=L.read(self.pilot/'FREEZE.json'); full,r=R.verify_all(self.pilot,F,self.W);self.assertFalse(full);self.assertEqual(len(r),2);self.assertEqual(sum(a['complete_predictions'] for a in r.values()),128);self.assertEqual(sum(a['inner_captured'] for a in r.values()),128)
        bank=R.verify_bank(self.pilot,F,self.W);self.assertEqual(sum(v['status']=='FITTED' for v in bank['models'].values()),63)
        for k,a in r.items():
            block=self.pilot/'blocks'/k
            for t in L.read(block/'locked/TASK_PLAN.json'):
                pred=L.read(block/'locked'/(t['task_id']+'.json'));i=t['null_id'] or 0; hashes=tuple(bank['models'][f'{s}_{i:02d}']['fit_sha256'] for s in t['sources']);self.assertEqual(pred['fit_sha256'],c.json_hash({'baseline':a['baseline']['fit_sha256'],'sources':hashes,'gate':pred['gate']}))
    def test_tampered_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,F=self.copy_pilot(tmp);d=root/'blocks/R00_F00_B010';p=d/'GENERALIZATION.json';p.write_bytes(p.read_bytes()+b' ')
            with self.assertRaisesRegex(c.Hold,'HOLD_BLOCK_DIAGNOSTIC_HASH'):R.verify_all(root,F,self.W)
    def test_partial_evaluation_forbidden(self):
        if self.pilot is None:self.skipTest('actual synthetic integration fixture not supplied')
        F=L.read(self.pilot/'FREEZE.json')
        with self.assertRaisesRegex(c.Hold,'HOLD_INCOMPLETE_MASTER_ROSTER'):R.evaluate(self.pilot,F,self.W,'0'*64)
        self.assertFalse((self.pilot/'evaluation').exists());self.assertFalse((self.pilot/'MASTER_PREDICTION_LOCK.json').exists())
    def test_structural_budget_explicit_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,F=self.copy_pilot(tmp);row=next(r for r in self.reg['rows'] if r['rep']==r['fold']==0 and r['budget']==150);bank=R.verify_bank(root,F,self.W);d=R.block_fit(root,F,self.W,row,{},bank);v=R.verify_block(root,F,self.W,row)
            self.assertEqual((v['planned'],v['complete_predictions'],v['inner_captured']),(64,0,0)); self.assertEqual(v['baseline_failure'],'HOLD_ALLOCATION_ALL_FOLDS')
            for t in L.read(d/'locked/TASK_PLAN.json'):
                r=L.read(d/'locked'/(t['task_id']+'.json'));self.assertEqual(set(r['unavailable']),set(L.METHODS));self.assertEqual(set(r['unavailable'].values()),{'HOLD_ALLOCATION_ALL_FOLDS'})
if __name__=='__main__':unittest.main()
