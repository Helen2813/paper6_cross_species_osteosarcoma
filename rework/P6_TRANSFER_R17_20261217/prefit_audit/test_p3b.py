import unittest, tempfile
from p3b import *
from p6_clinical_core import Hold
from p6_clinical_prediction_lock_candidate import M0,MF,POS,NEG,SIGN,GATE

def row(i,j,b,s='PAN2',act='M0',missing=False):
    c=None if missing else .50
    v=.46 if b==40 else .52
    sign=1-v if act=='NEG' else v
    u={M0:c,MF:c,POS:v,NEG:1-v,SIGN:sign,GATE:None if act is None else c if act=='M0' else sign}
    return dict(rep=i,fold=j,budget=b,arm='SINGLE',sources=[s],target='PAN1',null_id=None,gate_action=act,weights={'PRIMARY_POOL':{'uno':u}})
def bank(act='POS',lost=0,s='PAN2'):
    return [row(i,j,b,s,act,i<lost and j==0 and b==40) for i,j,b in sorted(GRID)]
class Tests(unittest.TestCase):
    def test_positive(self):
        self.assertEqual(pair(bank())['P3b']['strict_direction_for_target_aggregation'],1)
    def test_abstentions(self):
        x=pair(bank('M0',3))
        self.assertEqual(x['P3b']['status'],'EVALUABLE')
        self.assertEqual(x['P3b_R09']['status'],'NOT_EVALUABLE')
        self.assertEqual(x['P3b']['missing_fallback_on_abstention'],[0,3])
        self.assertEqual(x['P3a']['status'],'NOT_EVALUABLE')
    def test_missing(self):
        x=pair(bank('NEG',3))
        self.assertEqual(x['P3b_full_planned_change_bounds'],[-1,-.94])
        self.assertIsNone(x['P3b']['strict_direction_for_target_aggregation'])
    def test_minimum(self):
        self.assertEqual(pair(bank('POS',2))['P3b']['status'],'EVALUABLE')
    def test_unknown(self):
        x=pair(bank(None))
        self.assertEqual(x['P3b_full_planned_change_bounds'],[-1,1])
        self.assertIsNone(x['P3b']['strict_direction_for_target_aggregation'])
    def test_geometry(self):
        x=bank()[:-1]
        with self.assertRaises(Hold):pair(x)
        with self.assertRaises(Hold):pair(x+[x[0]])
    def test_routing(self):
        x=bank();x[0]['weights']['PRIMARY_POOL']['uno'][GATE]=.1
        with self.assertRaises(Hold):pair(x)
    def test_sources(self):
        x={s:bank('POS',3 if s=='PAN2' else 0,s) for s in SRC['PAN1']}
        self.assertIsNone(target('PAN1',x)['summary']['P3b']['strict'])
        del x['PAN4']
        with self.assertRaises(Hold):target('PAN1',x)
    def test_rare(self):
        x=pair([row(i,j,b,act='POS' if i==0 else 'M0') for i,j,b in GRID])
        self.assertEqual(x['P3a']['status'],'NOT_EVALUABLE')
        self.assertEqual(x['P3b']['strict_direction_for_target_aggregation'],.1)
    def test_cutoff(self):
        self.assertEqual(A.HARM,-.02)
        r=row(0,0,40,act='POS')
        u=r['weights']['PRIMARY_POOL']['uno']
        u[M0]=.02;u[POS]=u[SIGN]=u[GATE]=0.;u[NEG]=1.
        self.assertEqual(A.derive(r)['J'],1)
    def test_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            def put(p,obj):
                p.parent.mkdir(exist_ok=True,parents=True);write_new(p,obj);return sha(p)
            slots={};results={};blocks={}
            for i,j,b in itertools.product(range(10),range(5),(10,20,40,80,150)):
                key='R%02d_F%02d_B%03d'%(i,j,b)
                blocks[key]={};k='block_'+key
                slots[k]={'task_ids':SRC['PAN1']}
                results[k]={'metrics':[dict(row(i,j,b,s,'POS'),task_id=s) for s in SRC['PAN1']]}
            for s in SRC['PAN1']:
                slots['source_'+s]={};results['source_'+s]={}
            f=d/'FREEZE.json'
            fh=put(f,dict(target='PAN1',regime='R2',clinical_authorization=False,blocks=blocks))
            bh=put(d/'EVAL_BINDING.json',dict(freeze_sha256=fh,slots=slots,clinical_authorization=False))
            receipts={}
            for k in slots:
                p=d/'checkpoints'/k
                h=put(p/'RESULT.json',results[k])
                receipts[k]=put(p/'RECEIPT.json',dict(slot=k,binding_sha256=bh,slot_binding_sha256=json_hash(slots[k]),result_sha256=h))
            sh=put(d/'SUMMARY.json',{'synthetic_only':True})
            mh=put(d/'MASTER_EVALUATION_LOCK.json',dict(scope='R09_SYNTHETIC_RESUMABLE_EVALUATION_CANDIDATE',status='COMPLETE_SYNTHETIC_EVALUATION',clinical_authorization=False,receipts=receipts,summary_sha256=sh,binding_sha256=bh))
            e=dict(evaluation=d,freeze=f,sha256=mh)
            self.assertEqual(target('PAN1',verified_inputs('PAN1','R2',e))['summary']['P3b']['strict'],1)
            with self.assertRaises(Hold):verified_inputs('PAN1','R4',e)
            (p/'RESULT.json').write_text('null')
            with self.assertRaises(Hold):verified_inputs('PAN1','R2',e)
