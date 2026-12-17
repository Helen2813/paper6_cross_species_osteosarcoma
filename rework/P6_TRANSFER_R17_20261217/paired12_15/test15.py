import unittest,numpy as np
import sensitivity as s,worlds as w,truth,train15 as tr
import P6_06B_SIM_EVAL_CONTRACT_r01 as h
import evaluate as ev
class Checks(unittest.TestCase):
    def test_oracle(self):
        self.assertAlmostEqual(truth.concordance(0,1),.5)
        for r in [.2,.6,-.4]:
            self.assertAlmostEqual(truth.concordance(r,1e6),.5+np.arcsin(r)/np.pi)
        for d in (.48,.5,.61,.68):
            self.assertAlmostEqual(truth.concordance(s.rc(d),s.NOM),d,places=11)
    def test_independence(self):
        a=w.cohort(21,3)
        for b in (w.cohort(21,2003),w.cohort(11,3)):
            self.assertFalse(np.array_equal(a[0],b[0]))
        self.assertEqual(sum(a[2]),32)
    def test_registry(self):
        for idx in range(4):
            _,_,e=w.cohort(21,idx)
            n,z=w.plans(e)
            self.assertEqual([[n.index(k) for k in x['test']] for x in z],s.splits(e))
    def test_parity(self):
        for idx in range(30):
            z,t,e=w.cohort(21,idx)
            tests=s.splits(e)
            tau,f,a,b,wt,ok=s.fast(t,e,tests)
            for k,te in enumerate(tests):
                po=sorted(set(range(58))-set(te))
                u=h.evaluation_support(t[po],e[po],t[te],e[te])
                self.assertEqual(ok[k],ev.status(u)=='PASS')
                self.assertAlmostEqual(tau[k],u.tau)
                if u.status=='PASS':
                    np.testing.assert_array_equal(a[f==k],np.array(te)[u.i])
                    np.testing.assert_array_equal(b[f==k],np.array(te)[u.j])
                    np.testing.assert_allclose(wt[f==k],u.weights,rtol=1e-13)
    def test_deltas(self):
        i=0
        while s.one(i)['failed']:i+=1
        z,t,e=w.cohort(21,i)
        pred=s.scores(z,i)
        out=s.one(i)
        for j in (0,8,15,23):
            vals=[]
            for te in s.splits(e):
                po=sorted(set(range(58))-set(te))
                u=h.evaluation_support(t[po],e[po],t[te],e[te])
                vals.append([h.uno_on_support(u,pred[j,0,k,te])-h.uno_on_support(u,pred[j,1,k,te]) for k in range(2)])
            self.assertAlmostEqual(np.mean(vals),out['delta'][j],places=12)
            a=np.array(vals).reshape(10,5,2)
            v=[a.mean(),*a.mean((0,1)),*[np.delete(a,k,axis=0).mean() for k in range(10)]]
            self.assertEqual(out['sign'][j],int(min(v)>1e-12)-int(max(v)<-1e-12))
    def test_schedule(self):
        self.assertEqual(len(set(tr.schedule('pilot',1))),53)
        self.assertEqual(len(set(tr.schedule('full',2))),400)
    def test_controls(self):
        for s0 in ('aligned','reversed','weak','null'):
            data,plans,strength,loads=w.generate(s0,0)
            self.assertEqual(len(plans),50)
            self.assertEqual(data[0].shape,(58,15034))
            self.assertEqual(strength==0,s0=='null')
            self.assertEqual(loads[0]<0,s0=='reversed')
