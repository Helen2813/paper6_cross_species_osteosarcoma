"""Artificial tests only. Reference tests are explicitly skipped if 0.23.1 absent.
Mocks check plumbing, not numerical agreement with sksurv. No scientific fits.
"""
import unittest,tempfile,copy,importlib.metadata as md
from pathlib import Path
from unittest.mock import patch
import numpy as np
import P6_06B_SIM_EVAL_CONTRACT_r01 as hist
import p6_clinical_prediction_lock_candidate as lk
import p6_clinical_eval_candidate as ev
import p6_clinical_aggregate_candidate as ag
import p6_06b_gate_support_audit as sup
H='a'*64; E='b'*64

def fixture():
    # 15 event patients and 8 censors in outer pool, 5 held-out patients.
    pool={f'P{i:02d}':(float(i+1),int(i<15)) for i in range(23)}
    test={'T0':(2.,1),'T1':(5.,1),'T2':(6.,0),'T3':(8.,1),'T4':(25.,0)}
    allrows=dict(pool,**test)
    t={'task_id':'a','target':'TARGET','sources':['SOURCE'],'arm':'SINGLE','null_id':None,'rep':0,'fold':0,'budget':10,'test_ids':list(test),'pool_ids':list(pool),'budget_ids':list(pool)[:10]+list(pool)[15:20],'outcome_sha256':lk.outcome_digest(allrows)}
    p={k:[0.]*len(test) for k in lk.METHODS}
    r={'task_id':'a','test_ids':list(test),'fit_sha256':H,'predictions':p,'gate':{'forced':'POS','action':'M0'},'unavailable':{}}
    return t,r,allrows

def close(td,t,r):
    d=Path(td)/'locked'; x=lk.publish_lock(d,[t],[r],freeze_sha256=H,fit_environment_sha256=E)
    kw=dict(expected_freeze_sha256=H,expected_fit_environment_sha256=E,expected_plan_sha256=lk.sha(d/'TASK_PLAN.json'))
    return d,x,kw

class SurvMock:
    @staticmethod
    def from_arrays(e,t):return e,t

def mk_ledger(a=1,u=.01,n_auth=50):
    return {(r,f):{'A':a if r*5+f<n_auth else 0,'U':u,'J':int(a==1 and r*5+f<n_auth and u<=ag.HARM),'U_pm':max(u,0.),'U_gate':u,'regret':0.,'P4':.01} for r in range(10) for f in range(5)}

class Tests(unittest.TestCase):
    def test_01_historical_hash_and_analytic_fixtures(self):
        ev.assert_reference_source(); counts=hist.metric_fixture_tests(False); self.assertGreater(counts['analytic'],10); self.assertEqual(counts['reference'],0)
    def test_02_event_quantile_not_all_time(self):
        tr=[1,2,3,100,200]; e=[1,1,1,0,0];self.assertAlmostEqual(hist.train_tau(tr,e),2.6)
    def test_03_cap_at_max_followup(self):
        self.assertEqual(hist.train_tau([1,2,2],[1,1,1]),np.nextafter(2.,-np.inf))
    def test_04_primary_pairs_and_ties(self):
        s=hist.evaluation_support([1,2,3,4,5],[1,0,1,1,1],[1,3,6],[1,1,0]);self.assertEqual(s.status,'PASS');self.assertAlmostEqual(hist.uno_on_support(s,[3,1,2]),2/(2+16/9));self.assertEqual(ev.support_report(s)['distinct_earlier_events'],2)
    def test_05_sensitivity_same_geometry(self):
        s=hist.evaluation_support([1,2,3,4,5],[1,0,1,1,1],[1,3,6],[1,1,0]);a=ev.same_tau_support(s,[1,2,3,4,5,8],[1,1,1,0,1,0],[1,3,6]);self.assertEqual(a.tau,s.tau);self.assertTrue(np.array_equal(a.i,s.i));self.assertTrue(np.array_equal(a.j,s.j));self.assertFalse(np.array_equal(a.weights,s.weights))
    def test_06_sensitivity_insufficient_followup(self):
        s=hist.evaluation_support([1,2,3,4,5],[1,0,1,1,1],[1,3,6],[1,1,0]);self.assertEqual(ev.same_tau_support(s,[1,2],[1,0],[1,3,6]).status,'SENSITIVITY_TAU_OUTSIDE_REFERENCE')
    def test_07_sensitivity_no_rescue(self):
        s=hist.evaluation_support([1,2,3],[1,1,1],[5,6],[1,0]);self.assertEqual(ev.same_tau_support(s,[1,2,8],[1,1,1],[5,6]).status,'PRIMARY_SUPPORT_UNAVAILABLE')
    def test_08_missing_reference_fails_closed(self):
        with patch.object(ev.md,'version',side_effect=md.PackageNotFoundError('scikit-survival')):
            with self.assertRaisesRegex(ValueError,'HOLD_SKSURV_NOT_INSTALLED'):ev.official_api()
    def test_09_wrong_reference_fails_closed(self):
        with patch.object(ev.md,'version',return_value='0.99'):
            with self.assertRaisesRegex(ValueError,'HOLD_SKSURV_VERSION'):ev.official_api()
    def test_10_immutable_lock(self):
        t,r,_=fixture()
        with tempfile.TemporaryDirectory() as td:
            d,x,kw=close(td,t,r);l,plan=lk.verify_lock(d,x,**kw);self.assertEqual(len(plan),1);self.assertFalse(l['scientific_metrics_computed'])
            with self.assertRaises(FileExistsError):lk.publish_lock(d,[t],[r],freeze_sha256=H,fit_environment_sha256=E)
    def test_11_tampered_prediction(self):
        t,r,_=fixture()
        with tempfile.TemporaryDirectory() as td:
            d,x,kw=close(td,t,r);(d/'a.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'HOLD_RECEIPT_DIGEST'):lk.verify_lock(d,x,**kw)
    def test_12_missing_task(self):
        t,r,_=fixture()
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError,'HOLD_INCOMPLETE_TASK_ROSTER'):lk.publish_lock(Path(td)/'locked',[t],[],freeze_sha256=H,fit_environment_sha256=E)
    def test_13_wrong_test_order(self):
        t,r,_=fixture();r['test_ids'].reverse()
        with self.assertRaisesRegex(ValueError,'HOLD_PREDICTION_IDENTITY'):lk.validate_record(r,t)
    def test_14_wrong_gate_routing(self):
        t,r,_=fixture();r['predictions'][lk.GATE][0]=1.
        with self.assertRaisesRegex(ValueError,'HOLD_GATE_PREDICTION_ROUTING'):lk.validate_record(r,t)
    def test_15_wrong_fit_freeze(self):
        t,r,_=fixture()
        with tempfile.TemporaryDirectory() as td:
            d,x,kw=close(td,t,r);kw['expected_freeze_sha256']='c'*64
            with self.assertRaisesRegex(ValueError,'HOLD_LOCK_PARENT'):lk.verify_lock(d,x,**kw)
    def test_16_complete_failure_explicit(self):
        t,r,_=fixture();r['predictions']={};r['gate']=None;r['unavailable']={k:'ARTIFICIAL_FAILURE' for k in lk.METHODS}
        with tempfile.TemporaryDirectory() as td:
            d,x,kw=close(td,t,r);self.assertEqual(len(lk.verify_lock(d,x,**kw)[1]),1)
    def test_17_shared_baseline_drift(self):
        t,r,_=fixture();t2=copy.deepcopy(t);t2.update(task_id='b',sources=['OTHER']);r2=copy.deepcopy(r);r2.update(task_id='b');r2['predictions'][lk.MF][0]=1
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError,'HOLD_SHARED_BASELINE_PREDICTION_DRIFT'):lk.publish_lock(Path(td)/'locked',[t,t2],[r,r2],freeze_sha256=H,fit_environment_sha256=E)
    def test_18_common_test_pool_drift(self):
        t,r,_=fixture();t2=copy.deepcopy(t);t2.update(task_id='b',sources=['OTHER']);t2['test_ids'].reverse()
        with self.assertRaisesRegex(ValueError,'HOLD_COMMON_TEST_POOL_DRIFT'):lk.validate_plan([t,t2])
    def test_19_mutated_outcome_receipt_rejected(self):
        t,r,data=fixture();data['T1']=(12.,1)
        with self.assertRaisesRegex(ValueError,'HOLD_OUTCOME_IDENTITY'):ev.evaluate_record(t,r,data,min_pairs=1,min_events=1,calibration_min_events=2)
    def test_20_mocked_official_api_routes_and_checks_tau(self):
        t,r,data=fixture();calls=[]
        def reference(a,b,p,tau,tied_tol):calls.append((len(a[0]),tau,tied_tol));return (.5,0,0,0,0)
        with tempfile.TemporaryDirectory() as td,patch.object(ev,'official_api',return_value=(reference,SurvMock)):
            d,x,kw=close(td,t,r);result=ev.evaluate_locked_batch(d,x,**kw,outcomes_by_target={'TARGET':data},min_pairs=1,min_events=1,calibration_min_events=2)[0]
        self.assertTrue(calls);self.assertTrue(all(c[1]==result['weights']['PRIMARY_POOL']['support']['tau'] and c[2]==1e-8 for c in calls));self.assertEqual(result['weights']['PRIMARY_POOL']['uno'][lk.M0],.5);self.assertEqual(result['calibration'][lk.POS]['status'],'NOT_EVALUABLE')
    def test_21_mocked_reference_mismatch_blocks(self):
        t,r,data=fixture()
        with patch.object(ev,'official_api',return_value=(lambda *a,**k:(.6,),SurvMock)):
            with self.assertRaisesRegex(ValueError,'HOLD_UNO_REFERENCE_MISMATCH'):ev.evaluate_record(t,r,data,min_pairs=1,min_events=1,calibration_min_events=2)
    def test_22_support_threshold_no_metric(self):
        t,r,data=fixture()
        with patch.object(ev,'official_api',return_value=(lambda *a,**k:self.fail('reference called despite insufficient support'),SurvMock)):
            out=ev.evaluate_record(t,r,data,min_pairs=999999,min_events=1,calibration_min_events=2)
        self.assertEqual(out['weights']['PRIMARY_POOL']['support']['status'],'INSUFFICIENT_PREFIT_SUPPORT');self.assertTrue(all(v is None for v in out['weights']['PRIMARY_POOL']['uno'].values()))
    def test_23_p3_sparse_authorizations(self):
        o=ag.contrast(mk_ledger(u=-.1,n_auth=6),mk_ledger(u=-.1,n_auth=20));self.assertEqual(o['P3a']['status'],'NOT_EVALUABLE');self.assertEqual(o['P3b']['status'],'EVALUABLE');self.assertAlmostEqual(o['P3b']['signed_difference'],.28);self.assertIsNone(o['P3a']['strict_direction_for_target_aggregation'])
    def test_24_p3_zero_authorizations_not_zero_conditional(self):
        o=ag.contrast(mk_ledger(a=0),mk_ledger(a=0));self.assertIsNone(o['P3a']['low']);self.assertIsNone(o['P3a']['high']);self.assertEqual(o['P3b']['signed_difference'],0.)
    def test_25_missing_decision_bounds(self):
        a=mk_ledger(u=-.1,n_auth=10);a[(0,0)].update(A=None,U=None,J=None)
        o=ag.full_bounds(list(a.values()));self.assertEqual(o['P3b']['full_planned_bounds'],[9/50,10/50]);self.assertEqual(o['P3a']['full_planned_conditional_bounds_if_authorization_exists'],[.9,1.])
    def test_26_paired_common_repetitions(self):
        a,b=mk_ledger(),mk_ledger(); a[(0,0)].update(A=None,U=None,J=None);b[(1,0)].update(A=None,U=None,J=None);b[(2,0)].update(A=None,U=None,J=None)
        o=ag.contrast(a,b);self.assertEqual(o['P3a']['complete_repetitions'],list(range(3,10)));self.assertEqual(o['P3a']['status'],'NOT_EVALUABLE');self.assertEqual(o['P3b']['status'],'NOT_EVALUABLE')
    def test_27_inevaluable_source_not_dropped(self):
        a=ag.contrast(mk_ledger(n_auth=0),mk_ledger());b=ag.contrast(mk_ledger(),mk_ledger());o=ag.strict_target_summary({'A':a,'B':b},['A','B']);self.assertIsNone(o['P3a']['strict']);self.assertEqual(o['P3a']['sources_evaluable'],1)
    def test_28_direction_denominator(self):
        keys=list('ABCDEFGH');v=dict.fromkeys(keys,.2);v['H']=None;o=ag.direction_rule(v,keys);self.assertEqual(o['K'],8);self.assertEqual(o['evaluable'],7);self.assertEqual(o['status'],'INCONCLUSIVE_NOT_CORROBORATED');v['H']=-.2;self.assertAlmostEqual(ag.direction_rule(v,keys)['nominal_positive_tail'],9/256);self.assertEqual(ag.direction_rule(v,keys,primary=False)['status'],'DESCRIPTIVE_ONLY')
    def test_29_p1_direction(self):
        o=ag.contrast(mk_ledger(u=.1),mk_ledger(u=-.1));self.assertAlmostEqual(o['P1']['signed_difference'],.2);self.assertAlmostEqual(o['P1_full_planned_change_bounds'][0],.2)
    def test_30_planned_grid_not_silent_drop(self):
        a,b=mk_ledger(),mk_ledger();a.pop((0,0))
        with self.assertRaisesRegex(ValueError,'HOLD_50_FOLD_REGISTRY'):ag.contrast(a,b)
    def test_31_baseline_not_counted_by_source(self):
        u={k:.5 for k in lk.METHODS};u[lk.MF]=.4
        r=dict(target='T',rep=0,fold=0,budget=10,weights={'PRIMARY_POOL':{'uno':u}})
        self.assertEqual(len(ag.p4_baseline_once([r,r])),1);self.assertAlmostEqual(ag.p4_baseline_once([r,r])[0]['P4'],.1)
    def test_32_06b_counts_synthetic(self):
        rs=[dict(cell='SIM06_000',replicate=str(i),events='10',regime='R0') for i in range(4)]
        ms=[dict(row=r,metrics={'confidence_action':a,'uno':{'M0_TUNED_RIDGE':.5,'M1_TRAIN_SIGN':u}}) for r,a,u in zip(rs,('POS','NEG','M0',None),(.6,None,.4,None))]
        cells=[{'cell':'SIM06_000','n_planned':4,'gate_coverage':{'n':3,'count':2}}];o=sup.gate_counts(rs,ms,cells,expected_per_cell=4)[0];self.assertEqual(o['authorized'],2);self.assertEqual(o['authorized_evaluable'],1);self.assertEqual(o['expected_auth_eval_50'],12.5)
        with self.assertRaisesRegex(ValueError,'INCOMPLETE_EVALUATION_ROSTER'):sup.gate_counts(rs,ms[:-1],cells,expected_per_cell=4)
    def test_33_unpinned_06b_archive_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.zip';p.write_bytes(b'not verified')
            with self.assertRaisesRegex(ValueError,'HOLD_NOT_PINNED_06B_EVALUATION_ZIP'):sup.audit(p)
    def test_34_binomial_example(self): self.assertAlmostEqual(sup.binomial_tail(50,63/500),.09160752085757094)
    def test_35_metric_routing(self):
        u={lk.M0:.5,lk.MF:.4,lk.POS:.3,lk.NEG:.7,lk.SIGN:.3,lk.GATE:.3}
        o=ag.derive({'weights':{'PRIMARY_POOL':{'uno':u}},'gate_action':'POS'});self.assertAlmostEqual(o['U'],-.2);self.assertEqual(o['J'],1);self.assertAlmostEqual(o['U_pm'],.2)
    def test_36_official_reference_gate(self):
        try:v=md.version('scikit-survival')
        except md.PackageNotFoundError:self.skipTest('HOLD: scikit-survival 0.23.1 not installed')
        if v!=hist.REF_VERSION:self.skipTest('HOLD: exact scikit-survival version missing')
        self.assertEqual(hist.metric_fixture_tests(True)['reference'],70)
        t,r,data=fixture();o=ev.evaluate_record(t,r,data,min_pairs=1,min_events=1,calibration_min_events=2);self.assertEqual(o['weights']['PRIMARY_POOL']['uno'][lk.M0],.5)

if __name__=='__main__':unittest.main(verbosity=2)
