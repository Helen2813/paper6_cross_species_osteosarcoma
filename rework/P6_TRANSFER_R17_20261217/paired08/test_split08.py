from evaluate08 import *
import tempfile,unittest
from p6_clinical_core import Hold
import copy
class Tests(unittest.TestCase):
    def setUp(self):
        self.d=copy.deepcopy(data_for('ALIGNED_RELIABLE_SIGNAL',8100))
        self.z=task(self.d,'ALIGNED_RELIABLE_SIGNAL',8100,0,10)
    def tearDown(self):
        d=data_for('ALIGNED_RELIABLE_SIGNAL',8100)
        saved=R.read(D/'bank'/'ALIGNED_RELIABLE_SIGNAL_8100.json')['payload']['data']
        self.assertEqual(base.validate(d),saved)
    def test_heldout(self):
        d=self.d;z=self.z;r=fit(z,d)
        d[2][z['test']]*=2;d[3][z['test']]=1-d[3][z['test']]
        for x in d[:2]:x[sorted(set(z['pool'])-set(z['train']))]+=55
        self.assertEqual(r,fit(z,d))
    def test_opposite_platform(self):
        for j,di in enumerate(R.DIRECTIONS):
            d=copy.deepcopy(data_for('ALIGNED_RELIABLE_SIGNAL',8100))
            def rows():return [x for x in fit(self.z,d)['rows'] if x['direction']==di]
            r=rows();d[j][self.z['test']]*=-11
            self.assertEqual(r,rows())
    def test_dev_labels(self):
        z=self.z;d=self.d;x=fit(z,d)['rows'];va=[z['train'][i] for i in x[0]['va']]
        d[2][va]=d[2][va][::-1];y=fit(z,d)['rows']
        for a,b in zip(x,y):
            if a['split']=='ONE_HALF':
                for key in ('beta','validation_hash','raw'):self.assertEqual(a[key],b[key])
    def test_parity_with_full_R07(self):
        d=self.d;z=self.z
        r=base.fit(d,z)
        for x in fit(z,d)['rows']:
            y=next(q for q in r['split'][x['split']]['rows'] if q['direction']==x['direction'] and q['arm']==x['arm'] and q['null_index'] is None)
            self.assertEqual(x['decision'],y['decision'])
            self.assertEqual(x['raw'],y['predictions']['SPLIT_SOURCE_RAW'])
            self.assertEqual(x['baseline']['pred'],y['predictions']['TARGET_TRAINED'])
    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/'replay'
            run(D/'bank',(D/'lock.sha256').read_text().strip(),d,replay=True)
            for k in ('rows.csv','summary.csv'):self.assertEqual(R.sha(D/'local'/k),R.sha(d/k))
    def test_bad_lock(self):
        with self.assertRaises(Hold):run(D/'bank','0'*64,D/'unused')
    def test_missing_action(self):
        d=self.d;z=self.z
        r=evaluate(z,d,fit(z,d)['rows'],False)
        for x in r:
            if not x['eligible']:
                self.assertIsNone(x['authorized']);self.assertIsNone(x['utility'])
    def test_content(self):
        with (D/'local/rows.csv').open() as f:r=list(csv.DictReader(f))
        self.assertTrue(any(not x['action'] for x in r))
        for x in r:
            if not x['action']:self.assertEqual(x['utility'],'')
            if x['action']=='M0' and x['baseline']:self.assertEqual(x['baseline'],x['gated'])
