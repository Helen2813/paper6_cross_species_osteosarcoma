import unittest,tempfile
from runner import *
from p6_clinical_core import Hold
class Tests(unittest.TestCase):
    def setUp(self):
        self.data=fixture()
        self.z=plan(self.data,'smoke')[0]
    def test_rosters(self):
        a,b,t,e,n,m,g,h,p=self.data
        for ix in (5,7):
            x=list(self.data);x[ix]=tuple(reversed(x[ix]))
            with self.assertRaises(Hold):validate(x)
        t[0]=0
        with self.assertRaises(Hold):validate(self.data)
    def test_splits(self):
        for k in ('train','test','inner'):
            x=dict(self.z)
            if k=='train':x[k]=self.z[k]+self.z['test'][:1]
            if k=='test':x[k]=self.z[k]+self.z['train'][:1]
            if k=='inner':x[k]=self.z[k][:-1]
            with self.assertRaises(Hold):slices(self.data,x)
    def test_registry(self):
        tasks=plan(self.data,'plan');self.assertEqual(len(tasks),1200)
        for i in range(0,len(tasks),6):
            block=tasks[i:i+6];prev=set()
            for z in block:
                self.assertEqual(z['test'],block[0]['test'])
                if z['reasons']:continue
                slices(self.data,z)
                self.assertTrue(prev<=set(z['train']));prev=set(z['train'])
                if isinstance(z['budget'],int):self.assertEqual(self.data[3][z['train']].sum(),z['budget'])
    def test_gate_unsupported(self):
        dec=A.gate_decision(R,np.arange(1.,5.),np.array([1,0,0,0]),np.arange(4.),1)
        self.assertNotEqual(dec['status'],'EVALUABLE_VALIDATION_GATE')
    def test_mutation(self):
        d=self.data;z=self.z
        def outcomes(data):
            f=fit(data,z);verify(data,z,f)
            return [x['rows'] for x in (f['base'],*f['split'].values())]
        ref=outcomes(d)
        unused=sorted(set(z['pool'])-set(z['train']))
        d[2][z['test']]*=11;d[3][z['test']]=1-d[3][z['test']]
        for mat in d[:2]:mat[unused]+=555
        self.assertEqual(ref,outcomes(d))
        for j,di in enumerate(R.DIRECTIONS):
            x=fixture();x[j][z['test']]*=-20
            alt=outcomes(x)
            for a,b in zip(ref,alt):
                self.assertEqual([r for r in a if r['direction']==di],[r for r in b if r['direction']==di])
                self.assertTrue(any(r['predictions']!=s['predictions'] for r,s in zip(a,b) if r['direction']!=di))
    def test_dev_isolation(self):
        z=self.z;local,args,times=slices(self.data,z);base=adapter.capture(local,*args,times)
        task=split_task(local,args[3],'ONE_HALF')
        def run():return adapter.split_capture(R,task,base,*args)['rows']
        before=run()
        # Rebuild the full-budget comparator after changing validation labels.
        ix=task['gate_validation'];args[2][ix]=args[2][ix][::-1]
        base=adapter.capture(local,*args,times)
        after=run()
        self.assertTrue(any(a['decision'] and b['decision'] and a['decision']!=b['decision'] for a,b in zip(before,after)))
        for a,b in zip(before,after):
            self.assertEqual(a.get('dev_fit'),b.get('dev_fit'))
            self.assertEqual(a.get('validation_score_hash'),b.get('validation_score_hash'))
            self.assertEqual(a.get('dev_raw_hash'),b.get('dev_raw_hash'))
