import unittest,copy
from fixture11 import build
from r11 import *
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.root=Path(cls.temp.name)/'inputs';cls.c=build(cls.root)
        cls.paths=inventory(cls.root,cls.c)
        cls.groups,cls.ids,cls.plans=replay(cls.paths,cls.c)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_pin(self):
        with self.assertRaisesRegex(ValueError,'HASH_MISMATCH'):inventory(self.root,spec())
    def test_inputs(self):
        self.assertEqual(len(self.paths),8)
        self.assertEqual([len(self.groups[p]) for p in POPS],[70,58,52,45])
    def test_wrong_membership(self):
        c=copy.deepcopy(self.c);paths=self.paths.copy()
        n='LOCAL_SOURCE_STRATA.json';r=json.loads(paths[n].read_bytes());r['au_strict'][0]='MISSING'
        f=Path(self.temp.name)/'bad.json';f.write_bytes(enc(r));paths[n]=f;c['pins'][n]=sha(enc(r))
        with self.assertRaisesRegex(ValueError,'SUBSETS'):replay(paths,c)
    def test_endpoint_conflict(self):
        raw=json.loads(self.paths['LOCAL_PROFILE_EVIDENCE.json'].read_bytes())
        raw[0]['survival_raw']='777'
        with self.assertRaisesRegex(ValueError,'PAIR_ENDPOINT_CONFLICT'):
            reg.paired_roster(raw,{reg.key(s,reg.STRAT):s['stratum_id'] for s in self.c['strata']})
    def test_missing_specimen(self):
        raw=json.loads(self.paths['LOCAL_PROFILE_EVIDENCE.json'].read_bytes())
        for r in raw:
            if r['donor']=='FAKE000':r['specimen']=''
        with self.assertRaisesRegex(ValueError,'PAIR_PROVENANCE'):
            reg.paired_roster(raw,{reg.key(s,reg.STRAT):s['stratum_id'] for s in self.c['strata']})
    def test_overlap(self):
        p=copy.deepcopy(self.plans);z=p[POPS[0]][0];z['train'][0]=z['test'][0]
        with self.assertRaisesRegex(ValueError,'OUTER_OVERLAP'):queue(self.groups,p)
    def test_inner(self):
        p=copy.deepcopy(self.plans);z=p[POPS[0]][0];z['inner_validation'][0].pop()
        with self.assertRaisesRegex(ValueError,'INNER_OVERLAP'):queue(self.groups,p)
    def test_seed(self):
        groups=self.groups;plans=self.plans;rows=queue(groups,plans)
        for z in rows:
            if z['reasons']:continue
            tr=z['train'];ev={i:groups[POPS[0]][j]['event'] for i,j in enumerate(tr)}
            seed=int.from_bytes(hashlib.sha256(json.dumps([681773,'R07_half',z['key']],separators=(',',':')).encode()).digest()[:8],'big')
            self.assertEqual([tr[i] for i in reg.stratified(list(ev),ev,2,seed)[0]],z['validation']['ONE_HALF'])
    def test_panels(self):
        for p in panels(self.paths,self.c,self.ids,self.groups[POPS[0]]):
            self.assertEqual(p['rna'].shape,p['array'].shape)
            self.assertTrue(np.all(p['rna'][0]==91));self.assertTrue(np.all(p['rna'][-1]==22))
            self.assertEqual(p['array'][0,:2].tolist(),[268,269])
            self.assertFalse(p['rna'].flags.writeable)
    def test_matrix(self):
        h='profile_id\tA\tB'
        for line,reason in [('X\t1\tnan','NONFINITE'),('X\t1\tinf','NONFINITE'),('X\t3','MATRIX_ROW'),('X\t1\t2\nX\t1\t2','MATRIX_ROW'),('Y\t1\t2','MATRIX_ROW')]:
            blob=gzip.compress((h+'\n'+line+'\n').encode())
            m=dict(bytes=len(blob),sha256=sha(blob),features=2,rows=1,header=sha(h.encode()))
            with self.assertRaisesRegex(ValueError,reason):matrix(blob,m,{'X'},['X'])
            m['header']='wrong'
            with self.assertRaisesRegex(ValueError,'HEADER_DIGEST'):matrix(blob,m,{'X'},['X'])
    def test_training_scope(self):
        z=queue(self.groups,self.plans)[0]
        a=np.arange(70*8,dtype=float).reshape(70,8)
        panel=dict(array=a,rna=a.copy());r=check_block(panel,z)
        for i in set(range(70))-set(z['train']):panel['rna'][i]*=-100
        self.assertEqual(r,check_block(panel,z))
    def test_checkpoint(self):
        out=Path(self.temp.name)/'check'
        ans=process(self.root,out,self.c,True,1)
        self.assertEqual(ans['status'],'PARTIAL')
        p=next((out/'LOCAL_ONLY').glob('A04_*.json'))
        q=json.loads(p.read_bytes());q['results'][0]['active'][0]=0;p.write_bytes(enc(q))
        with self.assertRaisesRegex(ValueError,'CHECKPOINT_CHANGED'):process(self.root,out,self.c,True,1)
        self.assertFalse(list(out.glob('*.zip')))
if __name__=='__main__':unittest.main()
