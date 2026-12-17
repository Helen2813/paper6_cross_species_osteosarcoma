"""Synthetic only. Mock reference checks are not official sksurv validation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import copy,tempfile,unittest,importlib.metadata as md
from pathlib import Path
from unittest.mock import patch
import numpy as np
import test_p6_clinical_r06 as syn
import test_p6_clinical_r06_eval as fix
import p6_clinical_inner_source_candidate as q
import p6_clinical_eval_candidate as ev
from p6_clinical_prediction_lock_candidate import METHODS,M0,MF,SIGN,GATE,outcome_digest
from p6_clinical_core import json_hash,Hold

class Diagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        syn.ModelTests.setUpClass();c=syn.ModelTests;cls.c=c;cls.s=c.source;cls.d=c.transfer
        x,t,e,n=c.target_data;ix={k:i for i,k in enumerate(n)};cls.bids=c.row['training'];cls.tids=c.row['test'];b=[ix[k] for k in cls.bids];v=[ix[k] for k in cls.tids]
        cls.x=x[b];cls.t=t[b];cls.e=e[b];cls.xt=x[v];cls.om={k:(float(t[i]),int(e[i])) for i,k in enumerate(n)}
        cls.task=dict(task_id='ARTIFICIAL',target=c.tar.name,sources=[c.src.name],arm='SINGLE',null_id=None,rep=0,fold=0,budget=10,test_ids=list(cls.tids),pool_ids=list(c.row['pool']),budget_ids=list(cls.bids),outcome_sha256=outcome_digest(cls.om))
        cls.record=dict(task_id='ARTIFICIAL',test_ids=list(cls.tids),fit_sha256=cls.d.sha256,predictions={m:v.tolist() for m,v in cls.d.predict(cls.xt,syn.GENES).items()},gate=copy.deepcopy(cls.d.gate),unavailable={})
        cls.inner=cls.capture();sx,st,se,sn=c.source_data;cls.splan=q.source_plan(c.src,sn,se,73104);cls.som={n:(float(st[i]),int(se[i])) for i,n in enumerate(sn)}
        cls.sdiag=q.capture_source(c.src,c.source,sx,st,se,sn,syn.GENES,cls.splan,json_hash(cls.splan))
    @classmethod
    def capture(cls,task=None,record=None,x=None,t=None,e=None):
        return q.capture_inner(cls.task if task is None else task,cls.record if record is None else record,cls.d,cls.c.tar,cls.c.reg,cls.x if x is None else x,cls.t if t is None else t,cls.e if e is None else e,cls.bids,syn.GENES)
    def innerlock(self,td,diag=None):
        d,h,kw=fix.close(td,self.task,self.record);p=Path(td)/'inner.json';ph=q.publish_inner(p,d,h,[self.inner if diag is None else diag],**kw);return d,h,kw,p,ph
    def source_lock(self,td,diag=None):
        kw=dict(expected_plan_sha=json_hash(self.splan),expected_parent_sha=self.s.fitted_hash,expected_cohort_sha=self.s.cohort_hash);p=Path(td)/'source.json';ph=q.publish_source(p,self.sdiag if diag is None else diag,**kw);return p,ph,kw
    @staticmethod
    def reference(a,b,p,tau,tied_tol):
        s=q.hist.evaluation_support(a[1],a[0],b[1],b[0]);assert s.tau==tau;return (q.hist.uno_on_support(s,p),)
    def test_01_inner_replays_selected_objective(self):
        self.assertEqual(self.inner['status'],'CAPTURED');self.assertAlmostEqual(self.inner['cv_selected_replay'],self.d.baseline.cv_scores[q.LAMBDAS.index(self.d.baseline.lam)],places=10);self.assertIn('NOT_INDEPENDENT',self.inner['selection_scope']);self.assertEqual([f['transform_sha256'] for f in self.inner['folds']],list(self.d.baseline.inner_transform_hashes))
    def test_02_inner_partition(self):
        seen=[]
        for f in self.inner['folds']:
            self.assertFalse(set(f['validation_ids'])&set(f['train_ids']));self.assertEqual(set(f['validation_ids']+f['train_ids']),set(self.bids));seen+=f['validation_ids']
        self.assertEqual(sorted(seen),sorted(self.bids))
    def test_03_budget_mutation_rejected(self):
        x=self.x.copy();x[0,0]+=1
        with self.assertRaisesRegex(Hold,'HOLD_INNER_BUDGET_BINDING'):self.capture(x=x)
        t=self.t.copy();t[0]+=100
        with self.assertRaisesRegex(Hold,'HOLD_INNER_BUDGET_BINDING'):self.capture(t=t)
    def test_04_outer_outcome_mutation_no_change(self):
        o=copy.deepcopy(self.om)
        for n in self.tids:o[n]=(o[n][0]+300,1-o[n][1])
        task=copy.deepcopy(self.task);task['outcome_sha256']=outcome_digest(o)
        self.assertEqual(self.capture(task=task),self.inner)
    def test_05_outer_predictions_do_not_change_inner_fit(self):
        x=self.xt.copy();x[1:]*=100;r=copy.deepcopy(self.record);r['predictions']={m:v.tolist() for m,v in self.d.predict(x,syn.GENES).items()};a=self.capture(record=r)
        self.assertEqual(a['folds'],self.inner['folds'])
    def test_06_inner_query_invariance_fixed_lambda(self):
        f=self.inner['folds'][0];ix={n:i for i,n in enumerate(self.bids)};tr=[ix[n] for n in f['train_ids']];v=[ix[n] for n in f['validation_ids']];xx=self.x[v].copy();xx[1:]*=100
        a,_,_=q.inner_fold_fit(self.x[tr],self.t[tr],self.e[tr],f['train_ids'],xx,f['validation_ids'],syn.GENES,self.c.sp,syn.MAP,self.inner['lambda_selected'],self.d.sources,f['gate']['seed'])
        self.assertEqual(a['fit_sha256'],f['fit_sha256']);self.assertEqual(a['gate'],f['gate']);self.assertTrue(all(a['predictions'][m][0]==f['predictions'][m][0] for m in METHODS))
    def test_07_reject_inner_overlap(self):
        d=copy.deepcopy(self.inner);d['folds'][0]['train_ids'].append(d['folds'][0]['validation_ids'][0])
        with self.assertRaises(Hold):q.validate_inner(self.task,self.record,d)
    def test_08_reject_changed_fit(self):
        r=copy.deepcopy(self.record);r['fit_sha256']='f'*64
        with self.assertRaisesRegex(Hold,'HOLD_INNER_PARENT_FIT'):self.capture(record=r)
    def test_09_reject_changed_routing(self):
        d=copy.deepcopy(self.inner);d['folds'][0]['predictions'][SIGN][0]+=1
        with self.assertRaisesRegex(Hold,'HOLD_R04_ROUTING'):q.validate_inner(self.task,self.record,d)
    def test_10_inner_lock_tamper_and_no_replace(self):
        with tempfile.TemporaryDirectory() as td:
            d,h,kw,p,ph=self.innerlock(td)
            with self.assertRaises(FileExistsError):q.publish_inner(p,d,h,[self.inner],**kw)
            p.write_text('{}')
            with self.assertRaisesRegex(Hold,'HOLD_INNER_DIGEST'):q.stability_from_locked_inner(p,ph,d,h,**kw)
    def test_11_inner_eval_common_tau_and_gap_mock(self):
        with tempfile.TemporaryDirectory() as td,patch.object(q,'official_api',return_value=(self.reference,fix.SurvMock)),patch.object(ev,'official_api',return_value=(self.reference,fix.SurvMock)):
            d,h,kw,p,ph=self.innerlock(td);r=q.evaluate_inner(p,ph,d,h,outcomes_by_target={self.task['target']:self.om},min_pairs=1,min_events=1,**kw)[0]
            self.assertTrue(all(f['support']['tau']==r['outer']['support']['tau'] for f in r['folds']));self.assertEqual(len(r['folds']),3)
            for m in METHODS:
                a=[f['uno'][m] for f in r['folds']]
                if None not in a and r['outer']['uno'][m] is not None:self.assertAlmostEqual(r['inner_minus_outer'][m],np.mean(a)-r['outer']['uno'][m])
                else:self.assertIsNone(r['inner_minus_outer'][m])
    def test_12_missing_support_not_zero_mock(self):
        with tempfile.TemporaryDirectory() as td,patch.object(q,'official_api',return_value=(self.reference,fix.SurvMock)),patch.object(ev,'official_api',return_value=(self.reference,fix.SurvMock)):
            d,h,kw,p,ph=self.innerlock(td);r=q.evaluate_inner(p,ph,d,h,outcomes_by_target={self.task['target']:self.om},min_pairs=10000000,min_events=1,**kw)[0];self.assertTrue(all(v is None for v in r['inner_minus_outer'].values()))
    def test_13_stability_denominators(self):
        with tempfile.TemporaryDirectory() as td:
            d,h,kw,p,ph=self.innerlock(td);r=q.stability_from_locked_inner(p,ph,d,h,**kw)[0];self.assertEqual(r['planned'],1);self.assertEqual(sum(r['inner_action'].values()),3);self.assertEqual(r['inner_sign_comparable'],3);self.assertEqual(sum(r['lambda'].values()),1)
        with tempfile.TemporaryDirectory() as td:
            d,h,kw,p,ph=self.innerlock(td,q.unavailable_inner(self.task,self.record,'SYNTHETIC_FAILURE'));r=q.stability_from_locked_inner(p,ph,d,h,**kw)[0];self.assertEqual(r['inner_action'],{'UNKNOWN':3});self.assertEqual(r['lambda'],{'UNKNOWN':1})
    def test_14_source_all_five_real_refits(self):
        self.assertEqual([f['status'] for f in self.sdiag['folds']],['CAPTURED']*5);self.assertEqual(len(set(f['fit_sha256'] for f in self.sdiag['folds'])),5);self.assertEqual(self.s.fitted.sha256,self.sdiag['parent_source_sha256']);self.assertTrue(all(f['diagnostics']['epochs']==120 for f in self.sdiag['folds']))
    def test_15_source_fold_query_invariance(self):
        x,t,e,n=self.c.source_data;f=self.sdiag['folds'][0];ix={k:i for i,k in enumerate(n)};tr=[ix[k] for k in f['train_ids']];v=[ix[k] for k in f['validation_ids']];xx=x[v].copy();xx[1:]*=100
        a=q.source_fold_fit(x[tr],t[tr],e[tr],f['train_ids'],xx,f['validation_ids'],syn.GENES,self.c.sp,syn.MAP,f['fit_seed']);self.assertEqual(a['fit_sha256'],f['fit_sha256']);self.assertEqual(a['predictions'][0],f['predictions'][0]);self.assertEqual(a['apparent'],f['apparent'])
    def test_16_source_plan_order_invariant(self):
        x,t,e,n=self.c.source_data;self.assertEqual(q.source_plan(self.c.src,n[::-1],e[::-1],73104),self.splan)
    def test_17_source_plan_changed_rejected(self):
        x,t,e,n=self.c.source_data;p=copy.deepcopy(self.splan);p['folds'][0]['fit_seed']+=1
        with self.assertRaisesRegex(Hold,'HOLD_SOURCE_CV_PLAN'):q.capture_source(self.c.src,self.s,x,t,e,n,syn.GENES,p,json_hash(p))
    def test_18_source_outcomes_changed_rejected_mock(self):
        om=copy.deepcopy(self.som);n=next(iter(om));om[n]=(om[n][0]+10,om[n][1])
        with tempfile.TemporaryDirectory() as td,patch.object(q,'official_api',return_value=(self.reference,fix.SurvMock)):
            p,ph,kw=self.source_lock(td)
            with self.assertRaisesRegex(Hold,'HOLD_SOURCE_DIAG_OUTCOMES'):q.evaluate_source(p,ph,**kw,outcomes_by_id=om,min_pairs=1,min_events=1)
    def test_19_source_eval_mock(self):
        with tempfile.TemporaryDirectory() as td,patch.object(q,'official_api',return_value=(self.reference,fix.SurvMock)),patch.object(ev,'official_api',return_value=(self.reference,fix.SurvMock)):
            p,ph,kw=self.source_lock(td);r=q.evaluate_source(p,ph,**kw,outcomes_by_id=self.som,min_pairs=1,min_events=1);self.assertFalse(r['source_selection_permitted']);self.assertEqual(r['planned_folds'],5);self.assertEqual(r['supported_folds'],5);self.assertAlmostEqual(r['heldout_mean_complete'],np.mean([f['heldout']['uno'] for f in r['folds']]));self.assertTrue(all(f['apparent']['support']['tau']==f['heldout']['support']['tau'] for f in r['folds']))
    def test_20_source_missing_fold_not_imputed_mock(self):
        d=copy.deepcopy(self.sdiag);d['folds'][0]=dict(self.splan['folds'][0],status='UNAVAILABLE',reason='SYNTHETIC_FAILURE')
        with tempfile.TemporaryDirectory() as td,patch.object(q,'official_api',return_value=(self.reference,fix.SurvMock)),patch.object(ev,'official_api',return_value=(self.reference,fix.SurvMock)):
            p,ph,kw=self.source_lock(td,d);r=q.evaluate_source(p,ph,**kw,outcomes_by_id=self.som,min_pairs=1,min_events=1);self.assertEqual(r['supported_folds'],4);self.assertIsNone(r['heldout_mean_complete']);self.assertIsNotNone(r['heldout_mean_available'])
    def test_22_reject_wrong_bound_source(self):
        task=copy.deepcopy(self.task);task['sources']=['WRONG_SOURCE']
        with self.assertRaisesRegex(Hold,'HOLD_INNER_ARM_BINDING'):self.capture(task=task)
    def test_23_source_validation_outcome_mutation_fixed_plan(self):
        x,t,e,n=self.c.source_data;f=self.sdiag['folds'][0];ix={k:i for i,k in enumerate(n)};tr=[ix[k] for k in f['train_ids']];v=[ix[k] for k in f['validation_ids']]
        tm=t.copy();em=e.copy();tm[v]+=1000;em[v]=1-em[v]
        # Fixed source-only plan: mutate all validation outcomes; adapter must
        # pass exactly the training slice to source_fold_fit.
        a=q.source_fold_fit(x[tr],tm[tr],em[tr],f['train_ids'],x[v],f['validation_ids'],syn.GENES,self.c.sp,syn.MAP,f['fit_seed'])
        self.assertEqual(a['fit_sha256'],f['fit_sha256']);self.assertEqual(a['predictions'],f['predictions'])
    def test_21_official_reference(self):
        try:version=md.version('scikit-survival')
        except md.PackageNotFoundError:self.skipTest('HOLD: scikit-survival 0.23.1 unavailable')
        if version!='0.23.1':self.skipTest('HOLD: wrong scikit-survival version')
        with tempfile.TemporaryDirectory() as td:
            d,h,kw,p,ph=self.innerlock(td);r=q.evaluate_inner(p,ph,d,h,outcomes_by_target={self.task['target']:self.om},min_pairs=1,min_events=1,**kw);self.assertEqual(len(r),1)
            p,ph,kw=self.source_lock(td);r=q.evaluate_source(p,ph,**kw,outcomes_by_id=self.som,min_pairs=1,min_events=1);self.assertEqual(r['supported_folds'],5)
if __name__=='__main__':unittest.main(verbosity=2)
