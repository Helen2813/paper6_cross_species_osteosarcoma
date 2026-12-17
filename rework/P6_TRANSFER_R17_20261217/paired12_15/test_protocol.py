import unittest,hashlib,csv
from protocol import *
def fixture():
    out=[]
    for i,f,d in itertools.product(range(10),range(5),DIRS):
        h=hashlib.sha256(f'{i}/{f}'.encode()).hexdigest()
        scores={k:.50 for k in SPEC['arms']};scores['WEIGHTED']=.51
        out.append(dict(**SPEC['primary_slice'],rep=i,fold=f,direction=d,allocated=True,
             fold_binding=h,support_binding=h,feature_binding=h,uno=scores,reasons=dict.fromkeys(scores)))
    return out
def main(x):return aggregate(x)[SPEC['primary_comparison']]
class Tests(unittest.TestCase):
    def setUp(self):self.x=fixture()
    def test_positive(self):
        r=main(self.x);self.assertAlmostEqual(r['main']['full_mean'],.01)
        self.assertEqual(r['descriptive_direction'],'POSITIVE')
    def test_negative(self):
        for r in self.x:r['uno']['WEIGHTED']=.48
        self.assertEqual(main(self.x)['descriptive_direction'],'NEGATIVE')
    def test_tie(self):
        for r in self.x:r['uno']['WEIGHTED']=.50
        self.assertEqual(main(self.x)['descriptive_direction'],'INCONCLUSIVE')
    def test_mixed(self):
        for r in self.x[1::2]:r['uno']['WEIGHTED']=.499
        self.assertEqual(main(self.x)['descriptive_direction'],'INCONCLUSIVE')
    def test_influential_repeat(self):
        for r in self.x:r['uno']['WEIGHTED']=.65 if r['rep']==0 else .499
        self.assertGreater(main(self.x)['main']['full_mean'],0)
        self.assertEqual(main(self.x)['descriptive_direction'],'INCONCLUSIVE')
    def test_one_missing(self):
        r=self.x[0];r['uno']['WEIGHTED']=None;r['reasons']['WEIGHTED']='SOLVER'
        x=main(self.x);self.assertEqual(x['descriptive_direction'],'NOT_EVALUABLE')
        self.assertEqual(x['main']['paired'],99);self.assertAlmostEqual(x['main']['bounds'][0],.0049)
        self.assertAlmostEqual(x['main']['bounds'][1],.0149)
    def test_missing_control(self):
        r=self.x[0];r['uno']['SHUFFLE_01']=None;r['reasons']['SHUFFLE_01']='SOLVER'
        x=aggregate(self.x);self.assertEqual(x['WEIGHTED_MINUS_SHUFFLE_MEAN']['main']['paired'],99)
        self.assertEqual(x['WEIGHTED_MINUS_EQUAL']['main']['paired'],100)
    def test_wrong_slice(self):
        for k,v in [('budget',10),('panel','H02'),('method','GATED'),('ipcw','FULL_COHORT'),('allocated',False)]:
            x=fixture();x[0][k]=v
            with self.assertRaises(ValueError):aggregate(x)
    def test_misalignment(self):
        self.x[1]['support_binding']='0'*64
        with self.assertRaises(ValueError):aggregate(self.x)
    def test_duplicate(self):
        with self.assertRaises(ValueError):aggregate(self.x[:-1]+self.x[:1])
    def test_incomplete(self):
        with self.assertRaises(ValueError):aggregate(self.x[1:])
    def test_bad_metric(self):
        for v in (float('nan'),float('inf'),1.1,True,None):
            self.x[0]['uno']['WEIGHTED']=v
            with self.assertRaises(ValueError):aggregate(self.x)
    def test_roster(self):
        with (D/'roster.csv').open() as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),48);self.assertEqual(sum(int(r['allocated']) for r in rows),1194)
        self.assertEqual(sum(x['role']=='PRIMARY_CANDIDATE' for x in rows),1)
        self.assertEqual(sum(x['role']=='PARTIAL_ONLY' for x in rows),2)
    def test_locks(self):
        self.assertFalse(SPEC['frozen']);self.assertFalse(SPEC['clinical_fit_authorized'])
