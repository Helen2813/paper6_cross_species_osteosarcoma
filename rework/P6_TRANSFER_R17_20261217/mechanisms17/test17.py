import tempfile,unittest
from assess import *
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=ex.generate('informative',1)
        cls.base=ex.train(cls.data)
    def test_outside(self):
        a,b,n,t,e,z=self.data
        a,b,t,e=[x.copy() for x in (a,b,t,e)]
        ix=[i for i,x in enumerate(n) if x not in z['train']]
        a[ix]+=999
        b[ix]*=-10
        t[ix]+=200
        e[ix]=1-e[ix]
        self.assertEqual(self.base,ex.train((a,b,n,t,e,z)))
    def test_signal(self):
        x=np.ones(128)
        self.assertGreater(oracle(x,.45,.65),.5)
        self.assertAlmostEqual(oracle(x,.45,.65)+oracle(x,-.45,.65),1)
        self.assertAlmostEqual(oracle(x,.45,0),.5)
    def test_oracle(self):
        v=np.array(self.base['rows'][0]['source'])
        rng=np.random.default_rng(7766)
        z,a,b,c=rng.normal(size=(4,160000))
        s=.45*sum(v[:12])*z+np.sqrt(1-.45**2)*np.linalg.norm(v[:12])*a+np.linalg.norm(v[12:])*b
        t=np.exp(-.65*z+np.sqrt(1-.65**2)*c)
        valid=np.minimum(t[::2],t[1::2])<TAU
        self.assertLess(abs(((s[::2]-s[1::2])*(t[::2]-t[1::2])<0)[valid].mean()-oracle(v,.45,.65)),.01)
    def test_matched(self):
        for sc in ['neutral','distractors','reversal']:
            data=ex.generate(sc,1)
            for k in [0,3,4]:np.testing.assert_array_equal(self.data[k],data[k])
            self.assertEqual(self.data[5],data[5])
    def test_arms(self):
        self.assertEqual(len(self.base['rows']),4)
        for v in self.base['rows']:
            self.assertEqual(v['warn'],v['corr']<0)
    def test_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'LOCK.json').write_text('{}')
            with self.assertRaises(ValueError):load(p,'invalid')
