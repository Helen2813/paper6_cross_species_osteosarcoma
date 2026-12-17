import copy,tempfile,unittest,json
from pathlib import Path
import numpy as np
import capture as c,evaluate as ev
from p6_clinical_core import Hold
from dataclasses import replace

class LockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data,plans=c.inputs('tiny')
        cls.z=plans[0]
        cls.bank=c.block('tiny',cls.data,cls.z)
    def trial(self,change,reason):
        b=copy.deepcopy(self.bank)
        change(b)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            name=b['key']+'.json'
            digest=c.write(folder/'LOCK.json',dict(spec=c.binding('tiny'),records={name:c.write(folder/name,b)}))
            with self.assertRaisesRegex(Hold,reason):ev.verify(folder,digest)
    def test_drop(self):self.trial(lambda b:b['rows'].pop(),'INCOMPLETE')
    def test_extra(self):self.trial(lambda b:b['rows'].append(b['rows'][0]),'DUPLICATE')
    def test_reverse(self):self.trial(lambda b:b['test_order'].reverse(),'PLAN')
    def test_missing_reason(self):self.trial(lambda b:b['rows'][0]['predictions'].pop('RAW_SOURCE'),'MISSING_REASON')
    def test_fit_failure(self):
        b=copy.deepcopy(self.bank)
        r=b['rows'][0]
        r['predictions'].pop('RAW_SOURCE')
        r['source_error']='SIMULATED_FAILURE'
        r['source']=None
        v=ev.score(self.data,b)[0]['metrics'][0]
        self.assertIsNone(v['uno'])
        self.assertEqual(v['reason'],'SIMULATED_FAILURE')
    def test_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            name=self.bank['key']+'.json'
            dig=c.write(folder/'LOCK.json',dict(spec=c.binding('tiny'),records={name:c.write(folder/name,self.bank)}))
            self.assertEqual(ev.evaluate(folder,dig)['checked'],8)
            with self.assertRaises(FileExistsError):c.write(folder/name,{})
            with self.assertRaisesRegex(Hold,'DIGEST'):ev.verify(folder,'0'*64)
            (folder/name).write_text('{}')
            with self.assertRaisesRegex(Hold,'DIGEST'):ev.verify(folder,dig)
    def test_heldout(self):
        a,b,t,e,n,g=self.data
        t,e=t.copy(),e.copy()
        ii=[n.index(i) for i in self.z['test']]
        t[ii]=np.arange(1,len(ii)+1)
        e[ii]=0
        changed=(a,b,t,e,n,g)
        self.assertEqual(self.bank,c.block('tiny',changed,self.z))
        self.assertEqual(ev.score(self.data,self.bank)[0]['support']['status'],'PASS')
        result=ev.score(changed,self.bank)[0]
        self.assertNotEqual(result['support']['status'],'PASS')
        self.assertTrue(all(x['uno'] is None for x in result['metrics']))
    def test_thresholds(self):
        s=ev.score(self.data,self.bank)[1]
        self.assertEqual(ev.status(replace(s,weights=np.ones(9))),'LOW_PAIRS')
        self.assertEqual(ev.status(replace(s,i=np.zeros(10),weights=np.ones(10))),'LOW_EARLY_EVENTS')
    def test_ties(self):
        rt=np.array([1,2,2,4,6,8,9,10.])
        re=np.array([1,1,0,0,1,1,0,1])
        tt=np.array([1,2,2,2,3,4,8,11.])
        ee=np.array([1,1,1,0,1,0,1,0])
        s=ev.h.evaluation_support(rt,re,tt,ee)
        self.assertIn((1,3),list(zip(s.i,s.j)))
        self.assertNotIn((1,2),list(zip(s.i,s.j)))
        for v in [tt,-tt,np.ones(len(tt)),tt*1e-9]:
            self.assertAlmostEqual(ev.h.uno_on_support(s,v),ev.scalar(rt,re,tt,ee,v,s.tau),places=12)
    def test_no_horizon(self):
        s=ev.h.evaluation_support([1,2,3],[1,0,0],[1,2],[1,1])
        self.assertEqual(ev.status(s),'NO_TRAIN_HORIZON')
    def test_fixed_deletion(self):
        b=self.bank
        s=ev.score(self.data,b)[1]
        name=b['test_order'][0]
        d=ev.influence([name],[b]*50,[s]*50)[name]
        _,_,t,e,n,_=self.data
        te=[n.index(x) for x in b['test_order']]
        po=sorted(set(range(len(n)))-set(te))
        k=te[1:]
        u=ev.h.evaluation_support(t[po],e[po],t[k],e[k])
        self.assertEqual(ev.status(u),'PASS')
        vals=[ev.h.uno_on_support(u,x['predictions']['RAW_SOURCE'][1:]) for x in b['rows']]
        self.assertAlmostEqual(d['delta'],(vals[0]+vals[1]-vals[2]-vals[3])/2,places=12)
