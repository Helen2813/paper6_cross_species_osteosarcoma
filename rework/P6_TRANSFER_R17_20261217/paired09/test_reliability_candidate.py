import unittest
import numpy as np
from collections import Counter
from p6_reliability_paired_candidate import *
from p6_clinical_core import strata_folds

def fixture(n=36,p=48):
    rng=np.random.default_rng(81);a=rng.normal(size=(n,p));b=.7*a+rng.normal(size=(n,p));b[:,:8]=a[:,:8];b[:,8:16]=-a[:,8:16];b[:,-1]=0.;a[:,-2]=1.;g=tuple('G%04d'%i for i in range(p));nms=tuple('D%04d'%i for i in range(n));t=np.exp(3-a[:,0]+rng.normal(size=n));e=np.arange(n)%3!=0
    return a,b,g,nms,t,e.astype(int)
class Tests(unittest.TestCase):
    def setUp(self):self.a,self.b,self.g,self.names,self.t,self.e=fixture();self.conf=Config(k=8,controls=20);self.r=fit_reliability(self.a,self.b,self.names,self.names,self.g,self.names,self.conf)
    def test_correlation_and_constants(self):
        np.testing.assert_allclose(self.r.rho[:8],1.);np.testing.assert_allclose(self.r.rho[8:16],-1.);self.assertFalse(self.r.active[-1]);self.assertFalse(self.r.active[-2]);self.assertEqual(self.r.arm_table['TOP'].indices,tuple(range(8)))
    def test_arms_all(self):
        self.assertEqual(len(self.r.arm_table),45);self.assertEqual(len(self.r.arm_table['STRUCTURAL_ALL'].indices),48);self.assertEqual(len(self.r.arm_table['PAIRED_VARIABLE_ALL'].indices),46);self.assertFalse(set(self.r.arm_table['TOP'].indices)&set(self.r.arm_table['BOTTOM'].indices))
    def test_controls_exact_strata(self):
        top=Counter(self.r.strata[i] for i in self.r.arm_table['TOP'].indices)
        for j in range(20):
            k=self.r.arm_table['RANDOM_%02d'%(j+1)];self.assertEqual(len(k.indices),8);self.assertEqual(Counter(self.r.strata[i] for i in k.indices),top)
    def test_weight_shuffle(self):
        w=self.r.arm_table['WEIGHTED'];self.assertAlmostEqual(w.weights.mean(),1.);self.assertTrue((w.weights>0).all());
        for j in range(20):
            q=self.r.arm_table['SHUFFLE_%02d'%(j+1)];self.assertEqual(q.indices,w.indices);np.testing.assert_array_equal(sorted(q.weights),sorted(w.weights))
            for k in set(self.r.strata[i] for i in w.indices):
                mask=[self.r.strata[i]==k for i in w.indices];np.testing.assert_array_equal(sorted(q.weights[mask]),sorted(w.weights[mask]))
    def test_determinism(self):self.assertEqual(self.r.sha256,fit_reliability(self.a,self.b,self.names,self.names,self.g,self.names,self.conf).sha256)
    def test_mismatched_roster(self):self.assertRaises(Hold,fit_reliability,self.a,self.b,self.names,self.names[::-1],self.g,self.names,self.conf)
    def test_outside_budget(self):self.assertRaises(Hold,fit_reliability,self.a,self.b,self.names,self.names,self.g,self.names[:-1],self.conf)
    def test_order(self):self.assertRaises(Hold,fit_reliability,self.a,self.b,self.names,self.names,self.g[::-1],self.names,self.conf)
    def test_too_few_pairs(self):self.assertRaises(Hold,fit_reliability,self.a[:5],self.b[:5],self.names[:5],self.names[:5],self.g,self.names[:5],self.conf)
    def test_transform_row_local(self):
        f=fit_transform(self.a[:24],self.g,self.r.arm_table['WEIGHTED']);x=self.a[24:];np.testing.assert_array_equal(f.apply(x[:1],self.g)[0],f.apply(x,self.g)[0]);np.testing.assert_array_equal(f.apply(x[:1],self.g)[0],f.apply(np.vstack([x[:1],x[1:]*1000]),self.g)[0])
    def test_constant_zero(self):
        f=fit_transform(self.a,self.g,self.r.arm_table['STRUCTURAL_ALL']);x=self.a.copy();x[:,-2]=100;self.assertTrue((f.apply(x,self.g)[:,-2]==0).all())
    def test_weighted_penalty_equivalence(self):
        w=self.r.arm_table['WEIGHTED'];f=fit_transform(self.a,self.g,w);z=f.apply(self.a,self.g);beta=np.linspace(-.1,.1,len(w.indices));u=(self.a[:,w.indices]-f.mean)/f.sd;np.testing.assert_allclose(z@beta,u@(beta*np.sqrt(w.weights)),atol=1e-12)
    def test_inner_heldout_mutation(self):
        n=self.names[:24];r=fit_reliability(self.a[:24],self.b[:24],n,n,self.g,n,self.conf);a=self.a.copy();b=self.b.copy();a[24:]*=100;b[24:]*=-100;self.assertEqual(r.sha256,fit_reliability(a[:24],b[:24],n,n,self.g,n,self.conf).sha256)
    def test_nonfinite(self):
        a=self.a.copy();a[0,0]=np.nan;self.assertRaises(Hold,fit_reliability,a,self.b,self.names,self.names,self.g,self.names,self.conf)
    def test_tie_disjoint(self):
        b=self.a.copy();r=fit_reliability(self.a,b,self.names,self.names,self.g,self.names,self.conf);self.assertFalse(set(r.arm_table['TOP'].indices)&set(r.arm_table['BOTTOM'].indices))
    def test_empty_event_inner_fold(self):
        n=self.names[:30];self.assertRaises(Hold,fit_arm,self.a[:30],self.b[:30],n,n,self.t[:30],self.e[:30],self.g,n,[n[i::3] for i in range(3)],'WEIGHTED','ARRAY_TO_RNA',Config(k=8,controls=2))
    def test_insufficient_selection_keeps_weighted(self):
        r=fit_reliability(self.a,self.b,self.names,self.names,self.g,self.names,Config(k=40,controls=2));self.assertNotIn('TOP',r.arm_table);self.assertIn('WEIGHTED',r.arm_table)
    def test_structural_without_reliability(self):
        n=self.names[:5];a=self.a[:5];b=self.b[:5];arm,h=select_arm(a,b,self.g,n,'STRUCTURAL_ALL',Config());self.assertEqual(len(arm.indices),48);self.assertEqual(h,select_arm(a,b*100,self.g,n,'STRUCTURAL_ALL',Config())[1])
    def test_real_nested_fit(self):
        n=self.names[:30];c=Config(k=8,controls=2);f=fit_arm(self.a[:30],self.b[:30],n,n,self.t[:30],self.e[:30],self.g,n,strata_folds(n,self.e[:30],3,681590),'WEIGHTED','ARRAY_TO_RNA',c);self.assertEqual(len(f.cv_receipts),3);p=f.predict_test(self.b[30:],self.names[30:],self.g);self.assertTrue(all(np.isfinite(v).all() for v in p.values()));self.assertRaises(Hold,f.predict_test,self.b[:1],n[:1],self.g)
        t=self.t.copy();t[30:]*=99;e=self.e.copy();e[30:]=1-e[30:];f2=fit_arm(self.a[:30],self.b[:30],n,n,t[:30],e[:30],self.g,n,strata_folds(n,e[:30],3,681590),'WEIGHTED','ARRAY_TO_RNA',c);self.assertEqual(f.sha256,f2.sha256)
        x=self.b[30:].copy();x[1:]*=999;p2=f2.predict_test(x,self.names[30:],self.g);self.assertTrue(all(p[k][0]==p2[k][0] for k in p))
if __name__=='__main__':unittest.main(verbosity=2)
