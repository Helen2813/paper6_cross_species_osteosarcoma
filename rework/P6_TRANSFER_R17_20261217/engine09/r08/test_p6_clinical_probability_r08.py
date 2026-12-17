"""Artificial unit and integration tests. No real clinical outcomes or scientific scoring."""
import copy,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(HERE),str(HERE/'r07'),str(HERE/'r08')]
import p6_clinical_probability_r08 as P
import p6_clinical_probability_runner_r08 as R8
import p6_clinical_prediction_lock_candidate as L
import p6_clinical_generalization_candidate as G
import p6_clinical_core as c
import P6_06B_SIM_EVAL_CONTRACT_r01 as H

class ProbabilityTests(unittest.TestCase):
    def setUp(self):
        self.rt=[1.,2.,3.,4.,5.];self.re=[1,0,1,1,0];self.tt=[1.,3.,6.,7.];self.te=[1,1,0,0];self.ts=[1.,3.];self.p=np.array([[.8,.4],[.9,.6],[.9,.7],[.9,.8]])
    def test_breslow_hand_ties(self):
        # two tied deaths at time 2; censor at 2 remains in risk set
        m=P.breslow_curve([1,2,2,2,4],[0,1,1,0,1],[0]*5,[0, np.log(2)],[1,2,3,4]);s=P.reconstruct(m,2,4)
        h=np.array([0,.5,.5,1.5]);np.testing.assert_allclose(s,np.exp(-np.array([1.,2.])[:,None]*h),atol=1e-14)
    def test_no_extrapolation(self):self.assertEqual(P.breslow_curve([1,2],[1,0],[0,0],[0],[1,3])['reason'],'GRID_BEYOND_BUDGET_FOLLOWUP')
    def test_no_event(self):self.assertEqual(P.breslow_curve([1,2],[0,0],[0,0],[0],[1,2])['reason'],'NO_BUDGET_EVENTS')
    def test_constant_shift(self):
        a=P.breslow_curve([1,2,3],[1,0,1],[1,2,3],[1.5,2.5],[1,2,3]);b=P.breslow_curve([1,2,3],[1,0,1],[1001,1002,1003],[1001.5,1002.5],[1,2,3]);np.testing.assert_array_equal(P.reconstruct(a,2,3),P.reconstruct(b,2,3))
    def test_extreme_lp(self):
        m=P.breslow_curve([1,2,3],[1,0,1],[-1000,0,1000],[-2000,2000],[1,2,3]);p=P.reconstruct(m,2,3);self.assertTrue(np.isfinite(p).all());self.assertTrue(np.all(p[:,1:]<=p[:,:-1]))
    def test_other_test_patient_no_effect(self):
        a=P.breslow_curve([1,2,3],[1,0,1],[1,2,3],[1.5,2.5],[1,2,3]);b=P.breslow_curve([1,2,3],[1,0,1],[1,2,3],[1.5,1000],[1,2,3]);self.assertEqual(a['log_cumhaz'],b['log_cumhaz']);np.testing.assert_array_equal(P.reconstruct(a,2,3)[0],P.reconstruct(b,2,3)[0])
    def test_test_order(self):
        a=P.breslow_curve([1,2,3],[1,0,1],[1,2,3],[1.5,2.5],[1,2,3]);b=P.breslow_curve([1,2,3],[1,0,1],[1,2,3],[2.5,1.5],[1,2,3]);np.testing.assert_array_equal(P.reconstruct(a,2,3),P.reconstruct(b,2,3)[::-1])
    def test_bad_hazard(self):
        m=P.breslow_curve([1,2],[1,1],[0,0],[0],[1,2]);m['log_cumhaz'][1]=-100
        with self.assertRaisesRegex(c.Hold,'MONOTONICITY'):P.reconstruct(m,1,2)
    def test_grid_pool(self):
        d={str(i):(float(i),1) for i in range(1,6)};g=P.grid_for_pool(list(d),d);self.assertEqual(len(g['times']),51);self.assertAlmostEqual(g['times'][0],1.4);self.assertEqual(g['tau'],H.train_tau(list(range(1,6)),[1]*5))
    def test_grid_forbids_extra_rows(self):
        with self.assertRaisesRegex(c.Hold,'POOL_ROSTER'):P.grid_for_pool(['A','B'],{'A':(1,1),'B':(2,1),'TEST':(3,1)})
    def test_brier_hand(self):
        o=P.local_brier(self.rt,self.re,self.tt,self.te,self.ts,self.p);self.assertEqual(o['status'],'EVALUABLE_LOCAL_ONLY');v=[(.64+.03)/4,(.16+.36/.75+.09/.75+.04/.75)/4];np.testing.assert_allclose(o['brier'],v,atol=1e-14);self.assertAlmostEqual(o['ibs'],sum(v)/2)
    def test_brier_censored_at_grid(self):
        t=[1,2,3,6,7];e=[1,0,1,0,0];p=np.vstack([self.p[0], [.9,.9],self.p[1:]]);q=P.local_brier(self.rt,self.re,t,e,self.ts,p);self.assertEqual(q['diagnostics'][1]['censored_before_or_at'],1);self.assertAlmostEqual(q['brier'][1],(.16+.36/.75+.09/.75+.04/.75)/5)
    def test_g_ties(self):
        rt=[1,2,2,4,5];re=[1,1,0,1,1];u,g=H.censor_km(rt,re);self.assertAlmostEqual(float(H.km_at(u,g,2)),2/3)
    def test_unsupported_grid(self):self.assertEqual(P.local_brier(self.rt,self.re,self.tt,self.te,[1,5],self.p)['status'],'NOT_EVALUABLE')
    def test_zero_g_support(self):
        # reverse KM reaches zero at 3; grid includes 3 but ref max=3 -> strict range fail.
        o=P.local_brier([1,2,3],[1,0,0],[1,2,4,5],[1,1,0,0],[1,3],self.p);self.assertEqual(o['status'],'NOT_EVALUABLE')
    def test_too_few_controls(self):self.assertEqual(P.local_brier(self.rt,self.re,[1,2,3,6],[1,1,1,0],self.ts,self.p)['reason'],'INSUFFICIENT_HORIZON_EVENTS_OR_CONTROLS')
    def test_tail_mask_invariance(self):
        t=np.array([1,3,3.1,100.]);e=np.array([1,1,1,0],bool);tt,te=P.tail_truncate(t,e,3.)
        for u in [1.,2.,3.]:np.testing.assert_array_equal((t<=u)&e,(tt<=u)&te);np.testing.assert_array_equal(t>u,tt>u)
        self.assertTrue(te[1]);self.assertGreater(tt[-1],3.)
    def test_reference_absence_is_hold(self):
        with patch.object(P.E,'official_api',side_effect=c.Hold('HOLD_SKSURV_NOT_INSTALLED')):
            with self.assertRaisesRegex(c.Hold,'HOLD_SKSURV'):P.reference_brier(self.rt,self.re,self.tt,self.te,self.ts,self.p)
    def test_official_brier_ibs(self):
        import importlib.metadata as md
        try:v=md.version('scikit-survival')
        except md.PackageNotFoundError:self.skipTest('HOLD exact scikit-survival 0.23.1 unavailable')
        if v!=H.REF_VERSION:self.skipTest('HOLD wrong scikit-survival version')
        for t,e in [(self.rt,self.re),([1,2,2,4,5],[1,1,0,1,1]),([1,2,3,4,5],[1,1,1,1,1])]:
            o=P.reference_brier(t,e,self.tt,self.te,self.ts,self.p);self.assertEqual(o['status'],'EVALUABLE_REFERENCE_VERIFIED')

class ReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=HERE/'R07_PILOT_PAN1_R2';cls.out=HERE/'R08_PILOT_PAN1_R2';cls.f,cls.w=R8.parent(cls.root);full,rc=R8.R.verify_all(cls.root,cls.f,cls.w);cls.receipts=rc;cls.k='R00_F00_B010';cls.a=rc[cls.k];cls.d,cls.plan,cls.records,cls.by,cls.grid,cls.b,_=R8.extract(cls.root,cls.w,cls.k,cls.a);cls.tid=next(iter(cls.plan));cls.t=cls.plan[cls.tid];cls.r=cls.records[cls.tid];cls.g=cls.by[cls.tid];cls.q=P.capture(cls.t,cls.r,cls.g,cls.b,cls.grid)
    def test_actual_receipt_replay(self):
        for k,a in self.receipts.items():R8.validate_block(self.root,self.w,k,a,L.read(self.out/'blocks'/(k+'.json')))
    def test_same_grid_budgets(self):self.assertEqual(L.read(self.out/'blocks/R00_F00_B010.json')['grid'],L.read(self.out/'blocks/R00_F00_B020.json')['grid'])
    def test_no_extra_budget_rows(self):
        with self.assertRaisesRegex(c.Hold,'BUDGET_ROSTER'):P.capture(self.t,self.r,self.g,dict(self.b,EXTRA=(1,1)),self.grid)
    def test_no_test_outcome_dependency(self):
        # Task digest changes if held-out outcomes change. Capture has no test outcome input.
        t=copy.deepcopy(self.t);t['outcome_sha256']='a'*64;self.assertEqual(P.capture(t,self.r,self.g,self.b,self.grid),self.q)
    def test_routing(self):
        g=self.r['gate'];orient=L.POS if g['forced']=='POS' else L.NEG;self.assertEqual(self.q['methods'][L.SIGN],self.q['methods'][orient]);self.assertEqual(self.q['methods'][L.GATE],self.q['methods'][L.M0 if g['action']=='M0' else orient])
    def test_boundary_zero_preserves_rank(self):
        count=0
        q=L.read(self.out/'blocks/R00_F00_B010.json')
        for r in q['records'].values():
            for m in [L.POS,L.NEG]:
                s=r['methods'][m]
                if s['status']=='CAPTURED' and s['scale']['status']=='BOUNDARY_ZERO':
                    a=P.reconstruct(s,len(self.t['test_ids']),51);self.assertTrue(np.all(a==a[0]));count+=1
        self.assertGreater(count,0)
    def test_tamper_rejected(self):
        q=copy.deepcopy(self.q);q['methods'][L.M0]['log_cumhaz'][-1]+=1
        with self.assertRaisesRegex(c.Hold,'CAPTURE_REPLAY'):P.validate_capture(self.t,self.r,self.g,self.grid,q,self.b)
    def test_unavailable_explicit(self):
        g=G.unavailable_diagnostic(self.t,self.r,'SYNTHETIC_TEST');q=P.capture(self.t,self.r,g,self.b,self.grid);self.assertTrue(all(m['status']=='NOT_EVALUABLE' for m in q['methods'].values()))
    def test_partial_master_blocked(self):
        with self.assertRaisesRegex(c.Hold,'INCOMPLETE_PARENT'):R8.master(self.out,self.root,self.f,self.receipts)

if __name__=='__main__':unittest.main(verbosity=2)
