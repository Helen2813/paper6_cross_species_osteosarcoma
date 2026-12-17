import copy,unittest,tempfile
from score10 import *
class Tests(unittest.TestCase):
    def test_rules(self):
        for sign,opposite in [('POS','NEG'),('NEG','POS')]:
            for i in range(11):
                for j in range(11-i):
                    x=[sign]*i+[opposite]*j+['M0']*(10-i-j)
                    self.assertEqual(choose(x,'SINGLE'),x[0])
                    self.assertEqual(choose(x,'MAJ6'),sign if i>=6 else opposite if j>=6 else 'M0')
                    for k,r in [(2,'AGREE2'),(3,'STRICT3')]:
                        self.assertEqual(choose(x,r),sign if i>=k and not j else opposite if j>=k and not i else 'M0')
    def test_unknown(self):
        x=['POS']*9+[None]
        self.assertEqual(choose(x,'SINGLE'),'POS')
        for rule in RULES[1:]:self.assertIsNone(choose(x,rule))
    def test_average(self):
        draws=[dict(action='NEG',mu=2,sd=2,raw=[4,6]),dict(action='NEG',mu=1,sd=1,raw=[0,3])]+[dict(action='M0')]*8
        self.assertEqual(decision(draws,'AGREE2')['pred'],[0,-2])
        self.assertEqual(decision(draws,'SINGLE')['pred'],[-4,-6])
        self.assertIsNone(decision(draws,'STRICT3')['pred'])
    def test_zero_coverage(self):
        x=metric([dict(authorized=0,joint=0,delta=0.,first_delta=0.)])
        self.assertIsNone(x['conditional_loss'])
        self.assertEqual(x['delta'],0)
    def test_unavailable(self):
        x=metric([dict(authorized=1,joint=None,delta=None,first_delta=None),dict(authorized=0,joint=0,delta=None,first_delta=None)])
        self.assertEqual(x['joint_max'],.5);self.assertIsNone(x['delta'])
    def test_matched(self):
        def row(i,u,a):
            return dict(scenario='S',world=1,fold=i,direction='A',delta=u,authorized=a)
        x=paired([row(0,-.02,1),row(1,0,0)],[row(0,-.02,1),row(1,.02,1)])
        self.assertEqual(x['expected_loss_single'],.5)
        self.assertEqual(x['expected_loss_rule'],1.)
    def test_mutations(self):
        sc,w=roster()[0];d=copy.deepcopy(data_for(sc,w));z=task(d,sc,w,0,10)
        x=fit_block(z,d)
        d[2][z['test']]*=3;d[3][z['test']]=1-d[3][z['test']]
        for m in d[:2]:m[sorted(set(z['pool'])-set(z['train']))]+=42
        self.assertEqual(fit_block(z,d),x)
        for i,di in enumerate(R.DIRECTIONS):
            a=copy.deepcopy(d);a[i][z['test']]*=-9
            y=fit_block(z,a)
            self.assertEqual([r for r in x['rows'] if r['direction']==di],[r for r in y['rows'] if r['direction']==di])
            self.assertTrue(any(r!=s for r,s in zip(x['rows'],y['rows'])))
    def test_invalid_digest(self):
        with self.assertRaises(R.Hold):read_all(D/'bank','0'*64)
    def test_single_parity(self):
        import split08
        sc,w=roster()[0];d=data_for(sc,w);z=task(d,sc,w,0,10)
        old=split08.fit(z,d)['rows'];new=fit_block(z,d)['rows']
        for x in new:
            prev=next(q for q in old if x['arm']==q['arm'] and x['direction']==q['direction'] and q['split']=='ONE_HALF')
            self.assertEqual(x['baseline'],prev['baseline']['pred'])
            self.assertEqual(x['draws'][0]['raw'],prev['raw'])
            self.assertEqual(x['policies']['SINGLE']['action'],prev['decision']['action'])
    def test_replay(self):
        with tempfile.TemporaryDirectory() as td:
            o=Path(td)/'local'
            run(D/'bank',(D/'digest.txt').read_text().strip(),o)
            for k in ('rows.csv','summary.csv'):self.assertEqual(R.sha(o/k),R.sha(D/'local'/k))
