import unittest
import bounds as b
from test_p3b import bank
class Bounds(unittest.TestCase):
    def test_cross(self):
        d=b.contrast((3,3),(4,3),150)
        self.assertEqual((d['lower'],d['upper'],d['direction']),(-2/150,4/150,'UNRESOLVED'))
    def test_edges(self):
        self.assertEqual(b.contrast((0,0),(0,0),150)['direction'],'EXACT_ZERO')
        self.assertEqual(b.contrast((3,0),(2,1),200)['direction'],'UNRESOLVED')
    def test_missing(self):
        d=b.target('PAN1',{s:bank('POS',3,s) for s in b.SRC['PAN1']})
        self.assertEqual((d['lower'],d['upper']),(.94,1))
    def test_unknown(self):
        d=b.target('PAN1',{s:bank(None,0,s) for s in b.SRC['PAN1']})
        self.assertEqual((d['lower'],d['upper']),(-1,1))
    def test_abstain(self):
        d=b.target('PAN1',{s:bank('M0',3,s) for s in b.SRC['PAN1']})
        self.assertEqual(d['direction'],'EXACT_ZERO')
    def test_roster(self):
        with self.assertRaises(ValueError):b.target('PAN1',{'PAN2':bank()})
    def test_global(self):
        d={t:b.contrast((0,0),(1,0),150) for t in b.SRC}
        self.assertEqual(b.overall(d)['descriptive'],'UP')
        d['PAN1']=b.contrast((0,150),(0,150),150)
        self.assertEqual(b.overall(d)['descriptive'],'INCONCLUSIVE')
