"""R09 tests. Mock checkpoint fixtures have no official metric claims."""
import copy, json, tempfile, unittest, sys
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import p6_clinical_resumable_evaluation_r09 as Q
L=Q.L;c=Q.c

class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)/'out';self.calls=[];self.sums=[];self.b={'scope':Q.SCOPE,'rank_master_sha256':'a'*64,'probability_master_sha256':'b'*64,'slots':{'block_1':{'kind':'BLOCK'},'block_2':{'kind':'BLOCK'},'source_a':{'kind':'SOURCE'}},'clinical_authorization':False,'environment':'TEST_ONLY','policy':'TEST_ONLY'}
    def calc(self,k):self.calls.append(k);return {'id':k,'fixture':'NOT_A_METRIC'}
    def val(self,k,q):c.require(q=={'id':k,'fixture':'NOT_A_METRIC'},'HOLD_TEST_PAYLOAD')
    def summary(self,o,b,v):self.sums.append(True);return {'test_only':True,'slots':sorted(b['slots'])}
    def runit(self,**kw):return Q.execute(self.root,self.b,self.calc,self.val,self.summary,**kw)
    def test_resume_exact(self):
        a=self.runit(max_new=1);self.assertEqual(a['done'],1);self.assertFalse((self.root/'SUMMARY.json').exists());p=self.root/'checkpoints/block_1/RESULT.json';h=L.sha(p)
        b=self.runit(max_new=1);self.assertEqual(b['done'],2);self.assertEqual(L.sha(p),h);self.assertFalse(self.sums)
        d=self.runit();self.assertEqual(d['status'],'COMPLETE_SYNTHETIC_EVALUATION');self.assertEqual(self.calls,['block_1','block_2','source_a']);self.assertEqual(self.sums,[True]);self.assertEqual(L.sha(p),h)
        self.assertEqual(self.runit(verify_only=True,expected_eval=d['master_sha256'])['new'],0);self.assertEqual(len(self.calls),3)
    def test_pending_ignored(self):
        self.runit(max_new=1);p=self.root/'checkpoints/.pending_block_2_aborted';p.mkdir();(p/'RESULT.json').write_text('partial');self.assertEqual(self.runit(verify_only=True)['done'],1);self.assertEqual(self.runit()['done'],3);self.assertTrue(p.exists())
    def test_real_exception_resume(self):
        orig=self.calc
        def fail(k):
            if k=='block_2':raise RuntimeError('simulated interrupt')
            return orig(k)
        with self.assertRaisesRegex(RuntimeError,'interrupt'):Q.execute(self.root,self.b,fail,self.val,self.summary)
        self.assertFalse((self.root/'SUMMARY.json').exists());self.assertEqual(self.runit(verify_only=True)['done'],1);self.assertEqual(self.runit()['done'],3);self.assertEqual(self.calls,['block_1','block_2','source_a'])
    def test_corrupt_result(self):
        self.runit(max_new=1);(self.root/'checkpoints/block_1/RESULT.json').write_text('{}')
        with self.assertRaisesRegex(c.Hold,'CHECKPOINT_DIGEST'):self.runit()
    def test_corrupt_receipt(self):
        self.runit(max_new=1);(self.root/'checkpoints/block_1/RECEIPT.json').write_text('{}')
        with self.assertRaisesRegex(c.Hold,'CHECKPOINT_DIGEST'):self.runit()
    def test_unplanned_slot(self):
        self.runit(max_new=1);(self.root/'checkpoints/extra').mkdir()
        with self.assertRaisesRegex(c.Hold,'UNPLANNED_CHECKPOINT'):self.runit()
    def test_changed_env_or_parent(self):
        self.runit(max_new=1);self.b['environment']='OTHER'
        with self.assertRaisesRegex(c.Hold,'EVAL_BINDING'):self.runit()
    def test_changed_policy(self):
        self.runit(max_new=1);self.b['policy']='OTHER'
        with self.assertRaisesRegex(c.Hold,'EVAL_BINDING'):self.runit()
    def test_premature_summary(self):
        self.runit(max_new=1);L.write_new(self.root/'SUMMARY.json',{'fake':True})
        with self.assertRaisesRegex(c.Hold,'PREMATURE_SUMMARY'):self.runit()
    def test_partial_finalize_rejected(self):
        self.runit(max_new=1)
        with self.assertRaisesRegex(c.Hold,'FINAL_INCOMPLETE'):Q.complete(self.root,self.b,self.val,self.summary)
    def test_interrupt_after_summary(self):
        old=Q.R.write_or_match
        def fail(p,q):
            if p.name=='MASTER_EVALUATION_LOCK.json':raise RuntimeError('interrupted before final lock')
            return old(p,q)
        with patch.object(Q.R,'write_or_match',side_effect=fail):
            with self.assertRaisesRegex(RuntimeError,'interrupted'):self.runit()
        p=self.root/'SUMMARY.json';h=L.sha(p);self.assertTrue(p.exists());self.assertFalse((self.root/'MASTER_EVALUATION_LOCK.json').exists());self.assertEqual(self.runit()['new'],0);self.assertEqual(L.sha(p),h)
    def test_final_tamper(self):
        self.runit();(self.root/'SUMMARY.json').write_text('{}')
        with self.assertRaisesRegex(c.Hold,'MASTER_CHANGED'):self.runit(verify_only=True)
    def test_external_wrong_digest(self):
        self.runit()
        with self.assertRaisesRegex(c.Hold,'EXTERNAL_EVALUATION_DIGEST'):self.runit(verify_only=True,expected_eval='c'*64)
    def test_external_digest_missing(self):
        self.runit(max_new=1)
        with self.assertRaisesRegex(c.Hold,'EXPECTED_MASTER_MISSING'):self.runit(verify_only=True,expected_eval='c'*64)
    def test_finalize_checks_parent(self):
        def bad():raise c.Hold('HOLD_PARENT_MUTATED')
        with self.assertRaisesRegex(c.Hold,'PARENT_MUTATED'):self.runit(pre_finalize=bad)
        self.assertFalse((self.root/'SUMMARY.json').exists());self.assertEqual(self.runit()['new'],0)
    def test_no_output_verify(self):
        with self.assertRaisesRegex(c.Hold,'NO_EVALUATION'):self.runit(verify_only=True)
        self.assertFalse(self.root.exists())
    def test_paths(self):
        with self.assertRaisesRegex(c.Hold,'SEPARATE_ROOTS'):Q.distinct_paths(self.root,self.root/'sub')

class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.t={'task_id':'T','target':'A','sources':['B'],'arm':'SINGLE','null_id':None,'rep':0,'fold':0,'budget':10};self.plan={'T':self.t}
        vals={m:.5 for m in L.METHODS};self.row=dict(self.t,gate_action='M0',weights={s:{'uno':vals.copy()} for s in Q.SCHEMES});self.prob=dict(self.t,weights={s:{m:{'status':'NOT_EVALUABLE','reason':'FIXTURE'} for m in L.METHODS} for s in Q.SCHEMES});self.result=dict(metrics=[self.row],generalization=[self.t.copy()],inner=[self.t.copy()],stability=[],probability=[self.prob])
    def test_valid(self):Q.check_block_result(self.result,self.plan)
    def test_missing_task(self):
        self.result['inner']=[]
        with self.assertRaisesRegex(c.Hold,'RESULT_TASK_COUNT'):Q.check_block_result(self.result,self.plan)
    def test_wrong_source(self):
        self.prob['sources']=['C']
        with self.assertRaisesRegex(c.Hold,'RESULT_TASK_IDENTITY'):Q.check_block_result(self.result,self.plan)
    def test_unofficial_brier(self):
        self.prob['weights']['PRIMARY_POOL'][L.M0]={'status':'EVALUABLE_LOCAL_ONLY','ibs':.1}
        with self.assertRaisesRegex(c.Hold,'UNVERIFIED_BRIER'):Q.check_block_result(self.result,self.plan)
    def test_nan_metric(self):
        self.row['weights']['PRIMARY_POOL']['uno'][L.M0]=float('nan')
        with self.assertRaisesRegex(c.Hold,'INVALID_METRIC'):Q.check_block_result(self.result,self.plan)
    def test_ibs_pair_denominator(self):
        rows=[]
        for i in range(50):
            q=copy.deepcopy(self.prob);q['rep'],q['fold']=divmod(i,5)
            for s in Q.SCHEMES:
                q['weights'][s][L.M0]={'status':'EVALUABLE_REFERENCE_VERIFIED','ibs':.2,'grid_sha256':'x'}
                if i<10:q['weights'][s][L.SIGN]={'status':'EVALUABLE_REFERENCE_VERIFIED','ibs':.3,'grid_sha256':'x'}
            rows.append(q)
        r=next(x for x in Q.summarize_ibs(rows) if x['method']==L.SIGN and x['scheme']=='PRIMARY_POOL');self.assertEqual(r['paired_available'],10);self.assertEqual(r['missing_reasons'],{'FIXTURE':40});self.assertAlmostEqual(r['mean_delta_ibs_vs_tuned_available'],.1)
        rows[0]['weights']['PRIMARY_POOL'][L.SIGN]['grid_sha256']='y'
        with self.assertRaisesRegex(c.Hold,'IBS_GRID_DRIFT'):Q.summarize_ibs(rows)
    def test_incomplete_ibs(self):
        with self.assertRaisesRegex(c.Hold,'IBS_50_FOLDS'):Q.summarize_ibs([self.prob])

class FullMockRosterTests(unittest.TestCase):
    """Exercise real summary/aggregation on artificial metric records only.
    Never routes mock numbers into the production CLI or scientific evidence.
    """
    def test_full_250_and_source_summary(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'eval';slots={};plans={}
            for i in range(10):
                for j in range(5):
                    for b in c.BUDGETS:
                        k=f'block_{i:02d}_{j:02d}_{b:03d}'
                        t=dict(task_id=k,target='A',sources=['B'],arm='SINGLE',null_id=None,rep=i,fold=j,budget=b)
                        slots[k]=dict(kind='BLOCK',block=k);plans[k]={k:t}
            slots['source_B']=dict(kind='SOURCE',source='B',cv_sha256=None)
            binding=dict(scope=Q.SCOPE,rank_master_sha256='a'*64,probability_master_sha256='b'*64,slots=slots,clinical_authorization=False,fixture='MOCK_METRICS_NOT_OFFICIAL')
            def calc(k):
                if k=='source_B':return dict(source='B',status='UNAVAILABLE',reason='FIXTURE')
                t=plans[k][k];auth=t['rep']<1 if t['budget']==10 else t['rep']<4;sign=.45 if auth else .55
                vals={L.M0:.5,L.MF:.49,L.POS:sign,L.NEG:1-sign,L.SIGN:sign,L.GATE:sign if auth else .5}
                r=dict(t,gate_action='POS' if auth else 'M0',weights={s:{'uno':vals.copy()} for s in Q.SCHEMES})
                prob=dict(t,weights={s:{m:dict(status='EVALUABLE_REFERENCE_VERIFIED',reference_version='0.23.1',ibs=.2 if m==L.M0 else .25,grid=[1.,2.],brier=[.2,.2] if m==L.M0 else [.25,.25]) for m in L.METHODS} for s in Q.SCHEMES})
                return dict(metrics=[r],generalization=[t.copy()],inner=[t.copy()],stability=[],probability=[prob])
            def validator(k,q):
                if k=='source_B':self.assertEqual(q,{'source':'B','status':'UNAVAILABLE','reason':'FIXTURE'})
                else:Q.check_block_result(q,plans[k])
            with patch('builtins.print'):
                r=Q.execute(out,binding,calc,validator,Q.summary_from_checkpoints,max_new=250)
                self.assertEqual(r['done'],250);self.assertFalse((out/'SUMMARY.json').exists())
                r=Q.execute(out,binding,calc,validator,Q.summary_from_checkpoints)
            self.assertEqual(r['done'],251);q=L.read(out/'SUMMARY.json');self.assertEqual(q['task_rows'],250);self.assertEqual(len(q['p4']),250);self.assertEqual(len(q['pair_summaries']),15);self.assertEqual(len(q['ibs_descriptive']),90)
            first=next(v for v in q['pair_summaries'] if v['scheme']=='PRIMARY_POOL' and v['low']==10 and v['high']==40)['contrast']
            self.assertEqual(first['P3a']['status'],'NOT_EVALUABLE');self.assertEqual(first['P3b']['status'],'EVALUABLE');self.assertIsNone(q['strict_target']['P3a']['strict'])
            self.assertEqual(Q.execute(out,binding,calc,validator,Q.summary_from_checkpoints,verify_only=True,expected_eval=r['master_sha256'])['done'],251)

class ActualParentTests(unittest.TestCase):
    def test_real_partial_parents_rejected_before_backend(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'result'
            with patch.object(Q.E,'official_api',side_effect=AssertionError('must not call backend')):
                with self.assertRaisesRegex(c.Hold,'INCOMPLETE_RANK_MASTER'):Q.run(Q.ROOT/'R07_PILOT_PAN1_R2',Q.ROOT/'R08_PILOT_PAN1_R2',out,'a'*64,'b'*64)
            self.assertFalse(out.exists())
    def test_missing_external_digest(self):
        with self.assertRaisesRegex(c.Hold,'EXTERNAL_MASTER_DIGESTS_REQUIRED'):Q.load_context(Q.ROOT/'R07_PILOT_PAN1_R2',Q.ROOT/'R08_PILOT_PAN1_R2',None,'b'*64)
    def test_official_backend_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);o=p/'out'
            with patch.object(Q,'load_context',return_value=None),patch.object(Q.E,'official_api',side_effect=c.Hold('HOLD_SKSURV_NOT_INSTALLED')):
                with self.assertRaisesRegex(c.Hold,'SKSURV_NOT_INSTALLED'):Q.run(p/'rank',p/'prob',o,'a'*64,'b'*64)
            self.assertFalse(o.exists())

if __name__=='__main__':unittest.main(verbosity=2)
