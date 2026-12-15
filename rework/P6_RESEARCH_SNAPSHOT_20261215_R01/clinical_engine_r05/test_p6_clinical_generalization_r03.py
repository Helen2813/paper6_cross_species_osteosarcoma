"""Artificial data tests; mocked Uno calls only test plumbing, not official agreement."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import copy,tempfile,unittest,importlib.metadata as md
from pathlib import Path
from unittest.mock import patch
import numpy as np
import test_p6_clinical_r06 as syn
import test_p6_clinical_r06_eval as fix
import p6_clinical_generalization_candidate as g
import p6_clinical_eval_candidate as ev
import p6_clinical_prediction_lock_candidate as lk
import p6_06b_actual_harm_audit as audit
from p6_clinical_calibration_candidate import calibration_slope

class GeneralizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Same synthetic recipe as R01, no real data or historical prediction arrays.
        syn.ModelTests.setUpClass()
        c=syn.ModelTests; cls.d=c.transfer; cls.row=c.row
        x,t,e,n=c.target_data; ix={k:i for i,k in enumerate(n)}
        cls.bids=list(c.row['training']);cls.tids=list(c.row['test'])
        b=[ix[k] for k in cls.bids]; q=[ix[k] for k in cls.tids]
        cls.x=x[b];cls.t=t[b];cls.e=e[b];cls.xt=x[q];cls.data={k:(float(t[i]),int(e[i])) for i,k in enumerate(n)}
        cls.task=dict(task_id='ARTIFICIAL',target=c.tar.name,sources=[c.src.name],arm='SINGLE',null_id=None,rep=0,fold=0,budget=10,test_ids=cls.tids,pool_ids=list(c.row['pool']),budget_ids=cls.bids,outcome_sha256=lk.outcome_digest(cls.data))
        cls.record=cls.make_record(cls.xt)
        cls.diag=cls.capture()
    @classmethod
    def make_record(cls,xt):
        return dict(task_id=cls.task['task_id'],test_ids=cls.tids,fit_sha256=cls.d.sha256,predictions={m:v.tolist() for m,v in cls.d.predict(xt,syn.GENES).items()},gate=copy.deepcopy(cls.d.gate),unavailable={})
    @classmethod
    def capture(cls,task=None,record=None,x=None,t=None,e=None,xt=None,bids=None):
        return g.capture_diagnostic(cls.task if task is None else task,cls.record if record is None else record,cls.d,cls.x if x is None else x,cls.t if t is None else t,cls.e if e is None else e,cls.bids if bids is None else bids,syn.GENES,cls.xt if xt is None else xt,cls.tids)
    def lock(self,td):
        d,h,kw=fix.close(td,self.task,self.record);p=Path(td)/'diagnostics.json';ph=g.publish_diagnostics(p,d,h,[self.diag],**kw);return d,h,kw,p,ph
    def evaluate(self,d,h,kw,p,ph,data=None,**options):
        defaults=dict(min_pairs=1,min_events=1,calibration_min_events=2);defaults.update(options)
        return g.evaluate_diagnostics(p,ph,d,h,outcomes_by_target={self.task['target']:self.data if data is None else data},**defaults,**kw)[0]
    @staticmethod
    def reference(a,b,p,tau,tied_tol):
        # Deliberate mock, not external numerical validation.
        s=g.hist.evaluation_support(a[1],a[0],b[1],b[0]);assert s.tau==tau;return (g.hist.uno_on_support(s,p),)
    def test_01_positive_scale_matches_univariate_cox(self):
        t=np.arange(1.,7.);e=np.ones(6);s=np.array([2.,0.,1.,-1.,.5,-.5]);o=g.fit_nonnegative_scale(t,e,s);self.assertEqual(o['status'],'FINITE_POSITIVE');ref=calibration_slope(t,e,s,scale_kind='LOG_RELATIVE_HAZARD');self.assertAlmostEqual(o['gamma'],ref['slope'],places=10)
    def test_02_negative_scale_boundary(self):
        t=np.arange(1.,7.);s=-np.array([2.,0.,1.,-1.,.5,-.5]);o=g.fit_nonnegative_scale(t,np.ones(6),s);self.assertEqual(o['status'],'BOUNDARY_ZERO');self.assertEqual(o['gamma'],0.)
    def test_03_scale_separation_and_constant(self):
        t=np.arange(1.,7.);e=np.ones(6);self.assertEqual(g.fit_nonnegative_scale(t,e,-t)['status'],'NOT_EVALUABLE');self.assertEqual(g.fit_nonnegative_scale(t,e,np.zeros(6))['status'],'NOT_EVALUABLE')
    def test_04_apparent_bound_to_actual_fit(self):
        self.assertEqual(self.diag['status'],'CAPTURED');self.assertEqual(self.diag['apparent'],{m:v.tolist() for m,v in self.d.predict(self.x,syn.GENES).items()});self.assertEqual(self.diag['scale']['events'],10)
    def test_05_reject_budget_mutation(self):
        x=self.x.copy();x[0,0]+=1
        with self.assertRaisesRegex(ValueError,'HOLD_DIAG_TRAINING_BINDING'):self.capture(x=x)
        t=self.t.copy();t[0]+=1
        with self.assertRaisesRegex(ValueError,'HOLD_DIAG_TRAINING_BINDING'):self.capture(t=t)
    def test_06_reject_fit_mismatch(self):
        r=copy.deepcopy(self.record);r['fit_sha256']='f'*64
        with self.assertRaisesRegex(ValueError,'HOLD_DIAG_FIT_BINDING'):self.capture(record=r)
    def test_07_reject_changed_outer_predictions(self):
        r=copy.deepcopy(self.record);r['predictions'][lk.MF][0]+=1
        with self.assertRaisesRegex(ValueError,'HOLD_DIAG_OUTER_REPLAY'):self.capture(record=r)
    def test_08_heldout_outcome_mutation(self):
        om=copy.deepcopy(self.data)
        for k in self.tids:om[k]=(om[k][0]+300,1-om[k][1])
        t=copy.deepcopy(self.task);t['outcome_sha256']=lk.outcome_digest(om);self.assertEqual(self.capture(task=t),self.diag)
    def test_09_other_test_covariate_mutation(self):
        x=self.xt.copy();x[1:]+=np.random.default_rng(77).normal(size=x[1:].shape)*100;r=self.make_record(x);d=self.capture(record=r,xt=x);self.assertEqual(d['scale'],self.diag['scale']);self.assertEqual(d['apparent'],self.diag['apparent']);self.assertTrue(all(r['predictions'][m][0]==self.record['predictions'][m][0] for m in lk.METHODS))
        if d['scaled_test_lp'] is not None:self.assertEqual(d['scaled_test_lp'][0],self.diag['scaled_test_lp'][0])
    def test_10_append_only_sidecar_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            d,h,kw,p,ph=self.lock(td)
            with self.assertRaises(FileExistsError):g.publish_diagnostics(p,d,h,[self.diag],**kw)
            p.write_text('{}')
            with patch.object(g,'official_api',return_value=(self.reference,fix.SurvMock)):
                with self.assertRaisesRegex(ValueError,'HOLD_DIAG_DIGEST'):self.evaluate(d,h,kw,p,ph)
    def test_11_incomplete_sidecar_roster(self):
        with tempfile.TemporaryDirectory() as td:
            d,h,kw=fix.close(td,self.task,self.record)
            with self.assertRaisesRegex(ValueError,'HOLD_DIAG_ROSTER'):g.publish_diagnostics(Path(td)/'d.json',d,h,[],**kw)
    def test_12_metric_common_horizon_mock(self):
        with tempfile.TemporaryDirectory() as td,patch.object(g,'official_api',return_value=(self.reference,fix.SurvMock)),patch.object(ev,'official_api',return_value=(self.reference,fix.SurvMock)):
            d,h,kw,p,ph=self.lock(td);o=self.evaluate(d,h,kw,p,ph)
        self.assertEqual(o['apparent']['support']['tau'],o['outer']['support']['tau']);self.assertEqual(o['apparent']['n'],len(self.bids));self.assertEqual(o['outer']['n'],len(self.tids));self.assertAlmostEqual(o['gap'][lk.M0],o['apparent']['uno'][lk.M0]-o['outer']['uno'][lk.M0]);self.assertAlmostEqual(o['paired_gap_difference_sign_vs_m0'],o['gap'][lk.SIGN]-o['gap'][lk.M0])
    def test_13_unsupported_metric_gap_not_zero(self):
        with tempfile.TemporaryDirectory() as td,patch.object(g,'official_api',return_value=(self.reference,fix.SurvMock)),patch.object(ev,'official_api',return_value=(self.reference,fix.SurvMock)):
            d,h,kw,p,ph=self.lock(td);o=self.evaluate(d,h,kw,p,ph,min_pairs=10000000)
        self.assertTrue(all(v is None for v in o['gap'].values()));self.assertIsNone(o['paired_gap_difference_sign_vs_m0'])
    def test_14_changed_evaluation_outcome_blocked(self):
        om=copy.deepcopy(self.data);om[self.tids[0]]=(1.,1-int(om[self.tids[0]][1]))
        with tempfile.TemporaryDirectory() as td,patch.object(g,'official_api',return_value=(self.reference,fix.SurvMock)):
            d,h,kw,p,ph=self.lock(td)
            with self.assertRaisesRegex(ValueError,'HOLD_DIAG_OUTCOME_IDENTITY'):self.evaluate(d,h,kw,p,ph,data=om)
    def test_15_explicit_unavailable_sidecar(self):
        v=g.unavailable_diagnostic(self.task,self.record,'ARTIFICIAL_MISSING')
        with tempfile.TemporaryDirectory() as td,patch.object(g,'official_api',return_value=(self.reference,fix.SurvMock)):
            d,h,kw=fix.close(td,self.task,self.record);p=Path(td)/'d.json';ph=g.publish_diagnostics(p,d,h,[v],**kw);o=self.evaluate(d,h,kw,p,ph)
        self.assertEqual(o['status'],'UNAVAILABLE');self.assertTrue(all(v is None for v in o['gap'].values()))
    def test_16_wrong_scaled_lp_rejected(self):
        d=copy.deepcopy(self.diag);d['scale'].update(status='FINITE_POSITIVE',gamma=1.);d['scaled_test_lp']=[x+1 for x in self.record['predictions'][lk.SIGN]]
        with self.assertRaisesRegex(ValueError,'HOLD_SCALED_TEST_SCORE'):g.validate_diagnostic(self.task,self.record,d)
    def test_17_harm_missing_bounds(self):
        self.assertEqual(audit.rate(151,2,152)['full_planned_bounds'],[2/152,3/152]);self.assertEqual(audit.rate(0,0,50)['observed'],None)
    def test_18_official_reference(self):
        try:v=md.version('scikit-survival')
        except md.PackageNotFoundError:self.skipTest('HOLD: exact scikit-survival 0.23.1 unavailable')
        if v!='0.23.1':self.skipTest('HOLD: wrong scikit-survival version')
        with tempfile.TemporaryDirectory() as td:
            d,h,kw,p,ph=self.lock(td);o=self.evaluate(d,h,kw,p,ph);self.assertIsNotNone(o['gap'][lk.M0])

if __name__=='__main__':unittest.main(verbosity=2)
