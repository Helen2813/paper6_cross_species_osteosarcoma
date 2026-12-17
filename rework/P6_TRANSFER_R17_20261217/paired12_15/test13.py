import unittest
from collections import Counter
import numpy as np
import transfer as m
from synthetic import fixture,inputs,test_data
from p6_clinical_core import Hold, array_hash
from scipy.stats import spearmanr

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=fixture(96)
        cls.x=inputs(cls.data)
        cls.b=m.prepare(*cls.x)
        cls.f=next(m.train(cls.b,['WEIGHTED'],[]))
        cls.out=test_data(cls.data,cls.f['direction'])
    def reject(self,i,value):
        x=self.x.copy()
        x[i]=value
        with self.assertRaises(Hold):m.prepare(*x)
    def test_rna(self):self.reject(3,self.x[3][::-1])
    def test_label(self):self.reject(4,self.x[4][::-1])
    def test_gene(self):self.reject(8,self.x[8][::-1])
    def test_split(self):self.reject(9,dict(self.x[9],test=self.x[2][:2]))
    def test_inner(self):self.reject(9,dict(self.x[9],inner_validation=[self.x[2]]*3))
    def test_budget(self):self.reject(9,dict(self.x[9],budget=10))
    def test_predict_ids(self):
        x,n,g=self.out
        with self.assertRaises(Hold):m.predict(self.f,x,n[::-1],g)
    def test_no_other_patient_effect(self):
        x,n,g=self.out
        y=x.copy()
        y[0]+=100
        for k,s in m.predict(self.f,x,n,g).items():
            q=m.predict(self.f,y,n,g)[k]
            self.assertNotEqual(q[0],s[0])
            np.testing.assert_array_equal(q[1:],s[1:])
    def test_outside_training(self):
        a,b,t,e,n,g,z=self.data
        mask=[i for i,v in enumerate(n) if v not in z['train']]
        aa,bb,tt,ee=[v.copy() for v in (a,b,t,e)]
        aa[mask]*=-100
        bb[mask]+=30
        tt[mask]*=7
        ee[mask]=1-ee[mask]
        new=m.prepare(*inputs((aa,bb,tt,ee,n,g,z)))
        fit=next(m.train(new,['WEIGHTED'],[]))
        for k in ['source','target']:
            u,v=self.f[k],fit[k]
            for j in ['lambda','inner_receipts','final_reliability_hash','scores']:self.assertEqual(u[j],v[j])
            np.testing.assert_array_equal(u['beta'],v['beta'])
    def test_inner_mutation(self):
        x=self.x.copy()
        x[0]=x[0].copy()
        x[0][~self.b[6][0][0]]*=100
        other=m.prepare(*x)
        self.assertEqual(self.b[6][0][2].sha256,other[6][0][2].sha256)
        self.assertNotEqual(self.b[6][-1][2].sha256,other[6][-1][2].sha256)
    def test_weights(self):
        rel=self.b[6][-1][2]
        arm=rel.arm_table['WEIGHTED']
        self.assertEqual(arm.indices,rel.arm_table['PAIRED_VARIABLE_ALL'].indices)
        self.assertEqual(arm.indices,tuple(range(2,96)))
        w=np.array([.25+.75*max(0,spearmanr(self.x[0][:,i],self.x[1][:,i]).statistic) for i in arm.indices])
        np.testing.assert_allclose(w/w.mean(),arm.weights)
    def test_reference(self):
        a,b,n,_,_,t,e,g,_,plan,key=self.x
        fit=m.r.fit_arm(a,b,n,n,t,e,g,n,plan['inner_validation'],'WEIGHTED','ARRAY_TO_RNA',self.b[-1])
        self.assertEqual(fit.lambda_source,self.f['source']['lambda'])
        for k,v in m.predict(self.f,*self.out).items():
            np.testing.assert_allclose(v,fit.predict_test(*self.out)[k],rtol=0,atol=1e-12)
    def test_missing_top(self):
        f=next(m.train(self.b,['TOP'],[]))
        self.assertEqual(f['source_error'],'HOLD_ARM_NOT_SUPPORTED')
        self.assertEqual(m.predict(f,*self.out),{})
    def test_controls(self):
        for _,_,rel,_ in m.prepare(*inputs(fixture()))[6]:
            arms=rel.arm_table
            top=arms['TOP'].indices
            self.assertFalse(set(top)&set(arms['BOTTOM'].indices))
            def strata(idx):return Counter(rel.strata[i] for i in idx)
            def pairs(a):return Counter(zip([rel.strata[i] for i in a.indices],a.weights))
            for j in range(1,21):
                self.assertEqual(strata(top),strata(arms['RANDOM_%02d'%j].indices))
                self.assertEqual(pairs(arms['WEIGHTED']),pairs(arms['SHUFFLE_%02d'%j]))
    def test_null(self):
        a,b,c,d=m.train(self.b,['WEIGHTED'],[0])
        for u,v in [(a,c),(b,d)]:
            self.assertIs(u['target'],v['target'])
            self.assertNotEqual(array_hash(u['source']['beta']),array_hash(v['source']['beta']))
