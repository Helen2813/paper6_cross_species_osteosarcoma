"""Audit pair counts from per-split frequencies and contextualize low prevalence."""
from summarize09 import *
import unittest,copy,tempfile,math
def loadcsv(f):
    with (D/'report'/f).open() as fp:return list(csv.DictReader(fp))
def context():
    rows=loadcsv('frequency.csv');pairs=loadcsv('comparisons.csv');out=[]
    for b,a in itertools.product(('10','20'),ARMS):
        rr=[x for x in rows if x['arm']==a and x['budget']==b]
        require(len(rr)==1600 and not any(int(x['unknown']) for x in rr),'HOLD_FREQUENCY')
        r=next(t for t in pairs if t['budget']==b and t['scenario']=='ALL' and t['direction']=='BOTH' and t['arm']==a and t['contrast']=='redraw')
        n=[int(x['authorized']) for x in rr];p=sum(n)/(10*len(rr))
        both=sum(math.comb(i,2) for i in n);one=sum(i*(10-i) for i in n)
        require(one==int(r['one_only']) and one+both==int(r['union']),'HOLD_PAIR_PARITY')
        require(sum(int(x['positive'])*int(x['negative']) for x in rr)==int(r['opposite']),'HOLD_SIGN_PARITY')
        out.append(dict(budget=b,arm=a,authorization_rate=p,independent_equal_rate_jaccard=p/(2-p),
                        observed_jaccard=both/(one+both),repeat_given_authorization=2*both/(2*both+one),
                        never=sum(i==0 for i in n),once=sum(i==1 for i in n),at_least_five=sum(i>=5 for i in n),
                        always=sum(i==10 for i in n),total_series=len(n)))
    return out
class Tests(unittest.TestCase):
    def test_counts(self):self.assertEqual(len(context()),4)
    def test_categories(self):
        self.assertEqual(compare('NEG','POS'),'opposite')
        self.assertEqual(compare(None,'M0'),'unknown')
        self.assertEqual(compare('POS','M0'),'one_only')
    def test_constant(self):
        q=contrasts([['M0','M0']]*11)
        self.assertEqual(q['redraw']['both_abstain'],90)
        self.assertEqual(q['reseed']['both_abstain'],10)
    def test_lock(self):
        with self.assertRaises(R.Hold):list(read_results(D/'results','x'))
    def test_exclusion(self):
        sc,w=jobs()[0];d,old=original(sc,w,parent());z=old[0]['task']
        new=copy.deepcopy(d);te=z['test'];unused=sorted(set(z['pool'])-set(z['train']))
        for mat in new[:2]:mat[te+unused]+=321
        new[2][te]*=2;new[3][te]=1-new[3][te]
        self.assertEqual(block(z,new,old[0]['rows']),block(z,d,old[0]['rows']))
    def test_all_partitions(self):
        lock=parent()
        for sc,w in jobs():
            d,x=original(sc,w,lock)
            data=R.read(D/'results'/(name(sc,w)+'.json'))['payload']
            for b,q in zip(x,data):
                z=b['task'];tr=z['train'];e=d[3][tr]
                for v in q['draws']:
                    self.assertEqual(len(set(v['validation'])),len(tr)//2)
                    self.assertEqual(e[v['validation']].sum(),z['budget']//2)
                    self.assertTrue(set(v['validation'])<=set(range(len(tr))))
                    self.assertFalse(set(tr)&set(z['test']))
    def test_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            o=Path(tmp)/'rep'
            summarize(D/'results',(D/'results.sha256').read_text().strip(),o)
            for f in o.iterdir():self.assertEqual(R.sha(f),R.sha(D/'report'/f.name))
if __name__=='__main__':print(json.dumps(context(),indent=2))
