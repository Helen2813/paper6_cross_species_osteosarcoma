"""Only artificial inputs. No clinical data or frozen scientific outputs are read."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import unittest
from dataclasses import replace
from itertools import combinations
from unittest.mock import patch
import numpy as np
from scipy.optimize import check_grad
from scipy.special import logsumexp
import torch
torch.set_num_threads(1)
from p6_clinical_core import *
from p6_clinical_models import *
from p6_clinical_candidate_workflow import *
from p6_clinical_calibration_candidate import calibration_slope

MAP='a'*64
EVIDENCE='b'*64
NAMES=tuple('HALLMARK_SYNTHETIC_%02d'%i for i in range(50))
GENES=tuple('GENE_%03d'%i for i in range(80))
MEMBERS=[tuple(GENES[(i+j)%len(GENES)] for j in range(12)) for i in range(50)]

def gmt(members=MEMBERS):
    return ''.join('\t'.join([n,'synthetic only',*m])+'\n' for n,m in zip(NAMES,members)).encode()

def spec(members=MEMBERS, genes=GENES):
    raw=gmt(members); return make_hallmark_spec(raw,digest(raw),NAMES,genes)

def fake_cohort(name,E=70,C=30,disease='PDAC',lineage=None):
    rows=tuple(Identity(f'{name}:P{i}',f'{name}:SP{i}',f'{name}:K{i}') for i in range(E+C))
    patients=tuple(EligiblePatient(f'{name}:R{i:03d}',r,int(i<E)) for i,r in enumerate(rows))
    return Cohort(name,lineage or name,disease,'ELIGIBLE',True,rows,patients,EVIDENCE)

def clear(cs):
    return {tuple(sorted((a.lineage,b.lineage))):('CLEAR',EVIDENCE) for a,b in combinations(cs,2)}

def artificial(c,seed):
    rng=np.random.default_rng(seed); n=len(c.eligible); x=rng.normal(size=(n,len(GENES)))
    # Deliberate ties; artificial times, labels fixed by metadata design, not real patients.
    risk=x[:,:5].sum(1); t=np.maximum(1,np.round(40*np.exp(-risk/5)+rng.integers(1,50,n))).astype(float)
    e=np.array([p.event for p in c.eligible]); names=tuple(p.local_id for p in c.eligible)
    return x,t,e,names

class HallmarkTests(unittest.TestCase):
    def setUp(self):
        self.sp=spec(); self.x=np.random.default_rng(1).normal(size=(40,len(GENES))); self.names=tuple('T%d'%i for i in range(len(self.x)))
    def fit(self,x=None,sp=None):
        return fit_hallmark(self.x if x is None else x,self.names,GENES,self.sp if sp is None else sp,MAP)
    def test_01_common_annotation_only(self):
        self.assertEqual(common_gene_universe({'a':['a','b'],'b':['b','c']}),('b',))
    def test_02_exact_gmt_and_order(self):
        with self.assertRaisesRegex(Hold,'GMT_SHA256'): make_hallmark_spec(gmt(),'f'*64,NAMES,GENES)
        with self.assertRaisesRegex(Hold,'DUPLICATE_ID'): make_hallmark_spec(gmt(),digest(gmt()),NAMES[:-1]+NAMES[:1],GENES)
        self.assertEqual(self.sp.order,NAMES)
    def test_03_structural_minimum_and_fraction(self):
        m=list(MEMBERS); m[0]=GENES[:9]
        with self.assertRaisesRegex(Hold,'STRUCTURAL_COVERAGE'): spec(m)
        m[0]=tuple(GENES[:12])+tuple('ABSENT_%d'%i for i in range(13))
        with self.assertRaisesRegex(Hold,'STRUCTURAL_COVERAGE'): spec(m)
    def test_04_reference_duplicates_deduplicated(self):
        m=list(MEMBERS); m[0]=tuple(MEMBERS[0])+tuple([MEMBERS[0][0]]*9)
        a=spec(m); self.assertEqual(a.coverage[0][1:],(12,12,21)); self.assertEqual(len(a.members[0]),12)
        m[0]=tuple([GENES[0]]*12)
        with self.assertRaisesRegex(Hold,'STRUCTURAL_COVERAGE'): spec(m)
    def test_05_duplicate_indices_rejected(self):
        m=list(self.sp.members); m[0]=tuple([0]*12)
        with self.assertRaisesRegex(Hold,'INVALID_MEMBERSHIP'): self.fit(sp=replace(self.sp,members=tuple(m)))
    def test_06_reference_recalculation(self):
        a=self.fit(); z=a.transform(self.x,GENES)
        gene=(self.x-self.x.mean(0))/self.x.std(0)
        raw=np.array([gene[:,list(i)].mean(1) for i in self.sp.members]).T
        ref=(raw-raw.mean(0))/raw.std(0)
        np.testing.assert_allclose(z,ref,rtol=0,atol=1e-12)
    def test_07_nonfinite_rejected(self):
        x=self.x.copy(); x[0,0]=np.nan
        with self.assertRaisesRegex(Hold,'NONFINITE'): self.fit(x)
    def test_08_fold_variability_gate(self):
        x=self.x.copy(); x[:,:3]=0
        with self.assertRaisesRegex(Hold,'FOLD_VARIABILITY'): self.fit(x)
    def test_09_constant_pathway_mask(self):
        x=self.x.copy(); x[:,:6]=x[:,6:12]*(-1)
        a=self.fit(x); self.assertTrue(a.inactive[0]); self.assertTrue(np.all(a.transform(self.x,GENES)[:,0]==0))
    def test_10_no_test_variance_reactivation(self):
        x=self.x.copy(); x[:,0:2]=0; a=self.fit(x)
        self.assertEqual(len(a.usable[0]),10)
        q=self.x.copy(); q[:,0:2]*=99999
        np.testing.assert_array_equal(a.transform(q,GENES)[:,0],a.transform(self.x,GENES)[:,0])
    def test_11_query_batch_invariance(self):
        a=self.fit(); z=a.transform(self.x,GENES); q=self.x.copy(); q[1:]*=1000
        np.testing.assert_array_equal(z[0],a.transform(q,GENES)[0]); np.testing.assert_array_equal(z[0],a.transform(q[:1],GENES)[0]); np.testing.assert_array_equal(z[::-1],a.transform(self.x[::-1],GENES))
    def test_12_gene_order(self):
        a=self.fit()
        with self.assertRaisesRegex(Hold,'GENE_ORDER'): a.transform(self.x,GENES[::-1])
    def test_13_probe_median_and_ambiguity(self):
        a=make_probe_map(('p1','p2','p3','p4','p5'),(('p1','g1'),('p2','g1'),('p3','g2'),('p4','g2'),('p4','OTHER')),('g1','g2'))
        self.assertEqual(a.excluded,(('p4','AMBIGUOUS'),('p5','UNMAPPED')))
        z=np.array([[2.,4.,7.,999.,999.],[8.,2.,6.,999.,999.]])
        np.testing.assert_array_equal(a.transform(z,a.probe_ids),[[3,7],[5,6]])
        z[1]*=100; np.testing.assert_array_equal(a.transform(z,a.probe_ids)[0],[3,7])
    def test_14_missing_unique_mapping(self):
        with self.assertRaisesRegex(Hold,'COMMON_GENE_WITHOUT_UNIQUE_PROBE'): make_probe_map(('p',),(('p','a'),('p','b')),('a',))
    def test_15_hash_binds_training_rows(self):
        a=self.fit(); x=self.x.copy(); x[0,0]+=1
        self.assertNotEqual(a.sha256,self.fit(x).sha256)

class RegistryTests(unittest.TestCase):
    def setUp(self): self.cs=tuple(fake_cohort(n) for n in ('A','B','C'))
    def test_16_all_ordered_pairs(self):
        r=pair_registry(self.cs,clear(self.cs)); self.assertEqual(sum(x['status']=='PAIR_CANDIDATE' for x in r['pair_rows']),6)
    def test_17_shared_patient_outside_eligible(self):
        a,b,c=self.cs; b=replace(b,roster=b.roster+(a.roster[0],)); cs=(a,b,c)
        r=pair_registry(cs,clear(cs)); self.assertEqual(next(x['status'] for x in r['pair_rows'] if (x['source'],x['target'])==('A','B')),'HOLD_FULL_ROSTER_OVERLAP')
    def test_18_shared_component_different_literal_ids(self):
        a,b,c=self.cs; b=replace(b,roster=b.roster+(Identity('external','external_spec',a.roster[0].component),)); cs=(a,b,c)
        r=pair_registry(cs,clear(cs)); self.assertTrue(any(x['status']=='HOLD_FULL_ROSTER_OVERLAP' for x in r['pair_rows']))
    def test_19_unresolved_and_missing_clearance(self):
        a,b,c=self.cs; bad=replace(b,linkage_complete=False)
        self.assertEqual(pair_registry((a,bad,c),clear((a,bad,c)))['cohort_status']['B'],'HOLD_COHORT_NOT_CLEARED')
        r=pair_registry(self.cs,{})
        self.assertFalse(any(x['status']=='PAIR_CANDIDATE' for x in r['pair_rows']))
    def test_20_duplicate_lineages_and_cross_tumour(self):
        a,b,c=self.cs; b=replace(b,lineage=a.lineage)
        self.assertEqual(pair_registry((a,b,c),clear((a,b,c)))['cohort_status']['B'],'HOLD_MULTIPLE_CANONICAL_REPRESENTATIONS')
        b=replace(self.cs[1],disease='HGSOC'); r=pair_registry((a,b,c),clear((a,b,c)))
        self.assertTrue(any(x['status']=='SEPARATE_CROSS_TUMOUR_ARM' for x in r['pair_rows']))
    def test_21_patient_duplicate_and_floor(self):
        a=self.cs[0]; bad=replace(a,eligible=a.eligible+(a.eligible[0],))
        with self.assertRaises(Hold): validate_cohort(bad)
        with self.assertRaisesRegex(Hold,'EVENT_CENSOR_FLOOR'): validate_cohort(fake_cohort('small',49,30))
    def test_22_two_sources_and_full_ensemble(self):
        with self.assertRaisesRegex(Hold,'TRANSFER_ARM'): validate_transfer_arm(self.cs[:2],clear(self.cs[:2]),'A',['B'],'SINGLE')
        with self.assertRaisesRegex(Hold,'INCOMPLETE_ENSEMBLE'): validate_transfer_arm(self.cs,clear(self.cs),'A',['B'],'EQUAL_ENSEMBLE')
        self.assertEqual(validate_transfer_arm(self.cs,clear(self.cs),'A',['B','C'],'EQUAL_ENSEMBLE'),('B','C'))
    def test_23_split_partition_and_budget_nested(self):
        a=fake_cohort('BIG',200,50); r=split_budget_registry(a,111); self.assertEqual(len(r['rows']),250)
        self.assertTrue(all(r['allocation_feasible_all_folds'].values()))
        e={p.local_id:p.event for p in a.eligible}
        for rep in range(10):
            rr=[x for x in r['rows'] if x['rep']==rep and x['budget']==10]; self.assertEqual(len(set(sum((x['test'] for x in rr),()))),len(a.eligible)); self.assertEqual(sum(len(x['test']) for x in rr),len(a.eligible))
            for f in range(5):
                rr=[x for x in r['rows'] if x['rep']==rep and x['fold']==f]; prev=set()
                for x in rr:
                    train=set(x['training']); self.assertTrue(prev<=train); prev=train
                    self.assertFalse(train&set(x['test'])); self.assertEqual(sum(e[n] for n in train),x['budget']); self.assertEqual(sum(1-e[n] for n in train),x['actual_censors'])
                    self.assertEqual(set(sum(x['inner_validation'],())),train)
    def test_24_infeasible_retained_and_seed_repeat(self):
        a=self.cs[0]; r=split_budget_registry(a,111)
        self.assertEqual(r['allocation_feasible_all_folds'],{'10':True,'20':True,'40':True,'80':False,'150':False})
        self.assertEqual(r['sha256'],split_budget_registry(replace(a,eligible=a.eligible[::-1]),111)['sha256'])
        self.assertNotEqual(r['sha256'],split_budget_registry(a,112)['sha256'])
        self.assertEqual(len(r['rows']),250)
    def test_25_budget_binding_no_full_pool(self):
        a=self.cs[0]; r=split_budget_registry(a,111); row=r['rows'][0]; e={p.local_id:p.event for p in a.eligible}
        validate_budget_binding(a,r,0,0,10,row['training'],[e[n] for n in row['training']])
        with self.assertRaisesRegex(Hold,'BUDGET_ROSTER_BINDING'): validate_budget_binding(a,r,0,0,10,row['pool'],[e[n] for n in row['pool']])
        bad=dict(r); bad['rows']=[dict(x) for x in r['rows']]; bad['rows'][0]['training']=row['pool']
        with self.assertRaisesRegex(Hold,'SPLIT_REGISTRY_BINDING'): validate_budget_binding(a,bad,0,0,10,row['training'],[e[n] for n in row['training']])
    def test_26_twenty_paired_nulls(self):
        a=self.cs[0]; names=tuple(p.local_id for p in a.eligible); groups=tuple('A' if i%2 else 'B' for i in range(len(names)))
        out=source_null_assignments(names,groups,range(200,220)); self.assertEqual(len(out),20)
        lookup=dict(zip(names,groups)); self.assertEqual(out,source_null_assignments(names,groups,range(200,220)))
        for q in out:
            m=q['recipient_to_donor']; self.assertEqual(set(m),set(m.values())); self.assertTrue(all(lookup[a]==lookup[b] for a,b in m.items()))
        with self.assertRaises(Hold): source_null_assignments(names,groups,[1]*20)

class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cs=tuple(fake_cohort(n) for n in ('A','B','C')); cls.clearance=clear(cls.cs); cls.sp=spec(); cls.src=cls.cs[0]; cls.tar=cls.cs[1]
        x,t,e,n=artificial(cls.src,20); cls.source_data=(x,t,e,n)
        cls.source=fit_bound_source(cls.src,x,t,e,n,GENES,cls.sp,MAP,1111)
        cls.target_data=artificial(cls.tar,21); cls.reg=split_budget_registry(cls.tar,2222); cls.row=cls.reg['rows'][0]
        cls.base,cls.transfer=cls.fit_on_full_fixture(*cls.target_data)
    @classmethod
    def fit_on_full_fixture(cls,x,t,e,n):
        # Synthetic-only adapter: extract budget before calling learner APIs.
        lookup={a:i for i,a in enumerate(n)}; names=cls.row['training']; ii=[lookup[a] for a in names]
        b=fit_bound_baseline(cls.tar,cls.reg,0,0,10,x[ii],t[ii],e[ii],names,GENES,cls.sp,MAP)
        tr=fit_bound_transfer(cls.cs,cls.clearance,cls.tar.name,b,[cls.source],'SINGLE',x[ii],t[ii],e[ii],names,GENES)
        return b,tr
    def test_27_tied_breslow_independent_and_gradient(self):
        x=np.random.default_rng(1).normal(size=(30,4)); t=np.arange(30)//3+1.; e=np.arange(30)%2; b=np.array([.2,-.3,.1,.8]); a=Breslow(x,t,e)
        ref=sum(float(x[i]@b-logsumexp(x[t>=t[i]]@b)) for i in np.flatnonzero(e))
        self.assertAlmostEqual(a.ell_grad(b)[0],ref,places=10); self.assertLess(check_grad(lambda q:a.objective(q,.1)[0],lambda q:a.objective(q,.1)[1],b),1e-6)
    def test_28_torch_tied_loss_and_gradient(self):
        eta=np.array([.2,.7,-.6,1.3,.2]); t=np.array([1.,1.,2.,2.,3.]); e=np.array([1,1,1,0,1]); z=torch.tensor(eta,dtype=torch.float64,requires_grad=True)
        loss=torch_breslow_loss(z,t,e); loss.backward(); a=Breslow(eta[:,None],t,e)
        self.assertAlmostEqual(float(loss.detach()),a.objective(np.array([1.]),0)[0],places=12); self.assertAlmostEqual(float(z.grad.detach().numpy()@eta),a.objective(np.array([1.]),0)[1][0],places=12)
    def test_29_source_repeat_and_immutable(self):
        x,t,e,n=self.source_data; other=fit_bound_source(self.src,x,t,e,n,GENES,self.sp,MAP,1111)
        self.assertEqual(other.fitted_hash,self.source.fitted_hash); self.assertEqual(self.source.fitted.training_diagnostics['epochs'],120); self.assertTrue(all(not a.flags.writeable for a in self.source.fitted.weights))
    def test_30_inner_fit_and_lambda_grid(self):
        m=self.base.fitted; x,t,e,n=self.target_data; lookup={a:i for i,a in enumerate(n)}
        self.assertEqual(len(m.inner_diagnostics),3); self.assertTrue(all(len(r)==6 for r in m.inner_diagnostics)); self.assertEqual(len(m.final_diagnostics),2)
        for fold,h in zip(self.row['inner_validation'],m.inner_transform_hashes):
            names=tuple(a for a in self.row['training'] if a not in fold); ii=[lookup[a] for a in names]; self.assertEqual(h,fit_hallmark(x[ii],names,GENES,self.sp,MAP).sha256)
        scores=m.cv_scores; self.assertEqual(m.lam,max(l for l,v in zip(LAMBDAS,scores) if max(scores)-v<=1e-10))
    def test_31_all_nontraining_mutations(self):
        x,t,e,n=self.target_data; hold=[i for i,a in enumerate(n) if a not in self.row['training']]; query=next(i for i,a in enumerate(n) if a in self.row['test']); xm=x.copy(); tm=t.copy(); em=e.copy()
        tm[hold]+=1000; em[hold]=1-em[hold]; xm[[i for i in hold if i!=query]]*=1000
        b,tr=self.fit_on_full_fixture(xm,tm,em,n)
        self.assertEqual(b.fitted_hash,self.base.fitted_hash); self.assertEqual(tr.sha256,self.transfer.sha256)
        self.assertEqual(tr.gate,self.transfer.gate); self.assertEqual(self.source.fitted_hash,self.source.fitted.sha256)
        a=self.transfer.predict(x,GENES); d=tr.predict(xm,GENES)
        for key in a: self.assertEqual(a[key][query],d[key][query])
    def test_32_query_alone_and_reverse(self):
        x,_,_,_=self.target_data; a=self.transfer.predict(x,GENES); b=self.transfer.predict(x[:1],GENES); c=self.transfer.predict(x[::-1],GENES)
        for k in a: np.testing.assert_array_equal(a[k][:1],b[k]); np.testing.assert_array_equal(a[k][::-1],c[k])
    def test_33_policy_sign_and_abstain(self):
        t=np.arange(1,41.); e=np.ones(40); z=-t; g=confidence_gate(t,e,z,777); self.assertEqual(g['action'],'POS'); self.assertEqual(g['nperm'],999)
        self.assertEqual(confidence_gate(t,e,-z,777)['action'],'NEG'); self.assertEqual(confidence_gate(t,e,np.ones(40),777)['action'],'M0')
        with self.assertRaises(Hold): confidence_gate(t,e,np.full(40,np.nan),777)
    def test_34_identity_hard_gate_before_fitting(self):
        a,b,c=self.cs; b=replace(b,roster=b.roster+(a.roster[0],)); cs=(a,b,c); x,t,e,n=self.target_data; ii=[n.index(q) for q in self.row['training']]
        with self.assertRaises(Hold): fit_bound_transfer(cs,clear(cs),b.name,self.base,[self.source],'SINGLE',x[ii],t[ii],e[ii],self.row['training'],GENES)
    def test_35_failed_lambda_fails_task(self):
        x,t,e,n=self.target_data; ii=[n.index(q) for q in self.row['training']]
        with patch.object(Breslow,'fit_ridge',side_effect=Hold('HOLD_TEST_LAMBDA')):
            with self.assertRaisesRegex(Hold,'TEST_LAMBDA'): fit_baselines(x[ii],t[ii],e[ii],self.row['training'],GENES,self.sp,MAP,self.row['inner_validation'])
    def test_36_frozen_source_inactive_mask(self):
        w=self.source.fitted.weights; z=np.random.default_rng(7).normal(size=(3,50)); mask=np.zeros(50,dtype=bool); mask[0]=True; q=z.copy(); q[:,0]+=100000
        np.testing.assert_array_equal(mlp_score(z,w,mask),mlp_score(q,w,mask))
    def test_37_transfer_wrong_budget_rejected(self):
        x,t,e,n=self.target_data; ii=[n.index(q) for q in self.row['training']]; q=t[ii].copy(); q[0]+=1
        with self.assertRaisesRegex(Hold,'GATE_OUTCOME_BINDING'): fit_bound_transfer(self.cs,self.clearance,self.tar.name,self.base,[self.source],'SINGLE',x[ii],q,e[ii],self.row['training'],GENES)
    def test_38_gate_output_matches_policy(self):
        x,_,_,_=self.target_data; a=self.transfer.predict(x,GENES); g=self.transfer.gate
        np.testing.assert_array_equal(a['CLIN_M1_NEG'],-a['CLIN_M1_POS']); expect=a['CLIN_M1_POS'] if g['forced']=='POS' else a['CLIN_M1_NEG']; np.testing.assert_array_equal(a['CLIN_M1_TRAIN_SIGN'],expect)
        expect=a['CLIN_M0_TUNED_RIDGE'] if g['action']=='M0' else a['CLIN_M1_POS'] if g['action']=='POS' else a['CLIN_M1_NEG']; np.testing.assert_array_equal(a['CLIN_M1_CONFIDENCE_GATE'],expect)

    def test_39_actual_null_training_joint_outcomes(self):
        x,t,e,n=self.source_data; strata=tuple('stratum_'+str(i%2) for i in range(len(n))); seeds=tuple(range(400,420))
        a=source_null_assignments(n,strata,seeds)[0]; ii={k:i for i,k in enumerate(n)}; j=[ii[a['recipient_to_donor'][k]] for k in n]
        q=fit_bound_null_source(self.src,x,t,e,n,GENES,self.sp,MAP,1111,strata,seeds,1)
        self.assertEqual(q.kind,'NULL'); self.assertEqual(q.fitted.training_outcome_sha256,json_hash({'t':array_hash(t[j]),'e':array_hash(e[j])}))
        self.assertEqual(q.fitted.transform.sha256,self.source.fitted.transform.sha256)
        self.assertNotEqual(q.fitted_hash,self.source.fitted_hash)
        x,t,e,n=self.target_data; names=self.row['training']; ii=[n.index(k) for k in names]
        with self.assertRaisesRegex(Hold,'NULL_AS_OBSERVED'): fit_bound_transfer(self.cs,self.clearance,self.tar.name,self.base,[q],'SINGLE',x[ii],t[ii],e[ii],names,GENES)
        tr=fit_bound_transfer(self.cs,self.clearance,self.tar.name,self.base,[q],'SINGLE',x[ii],t[ii],e[ii],names,GENES,null_control=True)
        self.assertTrue(tr.gate['null_control']); self.assertEqual(tr.gate['null_id'],1)
    def test_40_actual_equal_ensemble(self):
        x,t,e,n=artificial(self.cs[2],23); s=fit_bound_source(self.cs[2],x,t,e,n,GENES,self.sp,MAP,3333)
        x,t,e,n=self.target_data; names=self.row['training']; ii=[n.index(k) for k in names]
        tr=fit_bound_transfer(self.cs,self.clearance,self.tar.name,self.base,[self.source,s],'EQUAL_ENSEMBLE',x[ii],t[ii],e[ii],names,GENES)
        z=self.base.fitted.transform.transform(x,GENES); a=self.source.fitted.contribution(z,self.sp); b=s.fitted.contribution(z,self.sp)
        np.testing.assert_array_equal(tr.predict(x,GENES)['CLIN_M1_POS'],(a+b)/2)
        rev=fit_bound_transfer(self.cs,self.clearance,self.tar.name,self.base,[s,self.source],'EQUAL_ENSEMBLE',x[ii],t[ii],e[ii],names,GENES)
        self.assertEqual(rev.sha256,tr.sha256)
    def test_41_ensemble_source_source_overlap(self):
        a,b,c=self.cs; c=replace(c,roster=c.roster+(a.roster[0],)); cs=(a,b,c)
        with self.assertRaisesRegex(Hold,'ENSEMBLE_SOURCE_OVERLAP'): validate_transfer_arm(cs,clear(cs),'B',['A','C'],'EQUAL_ENSEMBLE')
    def test_42_calibration_independent_reference(self):
        x,t,e,n=self.target_data; lp=x[:,0]*.4+x[:,1]*.2
        q=calibration_slope(t,e,lp,scale_kind='LOG_RELATIVE_HAZARD'); self.assertEqual(q['status'],'CANDIDATE_FINITE_SLOPE')
        ref=Breslow(lp[:,None],t,e); self.assertLess(abs(ref.ell_grad(np.array([q['slope']]))[1][0]),1e-7)
        a=calibration_slope(t,e,2*lp+3,scale_kind='LOG_RELATIVE_HAZARD'); self.assertAlmostEqual(a['slope'],q['slope']/2,places=10); self.assertAlmostEqual(a['se'],q['se']/2,places=10)
    def test_43_calibration_invalid_and_separation(self):
        t=np.arange(1,41.); e=np.ones(40)
        self.assertEqual(calibration_slope(t,e,-t,scale_kind='LOG_RELATIVE_HAZARD')['status'],'NOT_EVALUABLE')
        self.assertEqual(calibration_slope(t,e,np.ones(40),scale_kind='LOG_RELATIVE_HAZARD')['reason'],'NO_EVENTS_OR_CONSTANT_PI')
        self.assertEqual(calibration_slope(t,e,-t,scale_kind='NORMALIZED_SOURCE_SCORE')['reason'],'UNJUSTIFIED_LOG_HAZARD_SCALE')

    def test_44_fit_all_five_budgets(self):
        c=fake_cohort('HIGH',200,50); x,t,e,n=artificial(c,44); reg=split_budget_registry(c,4444); lookup={a:i for i,a in enumerate(n)}
        for budget in BUDGETS:
            row=next(r for r in reg['rows'] if (r['rep'],r['fold'],r['budget'])==(0,0,budget)); names=row['training']; ii=[lookup[a] for a in names]
            b=fit_bound_baseline(c,reg,0,0,budget,x[ii],t[ii],e[ii],names,GENES,self.sp,MAP)
            self.assertEqual(int(e[ii].sum()),budget); self.assertTrue(all(np.isfinite(v).all() for v in b.fitted.predict(x[:2],GENES).values()))
    def test_45_twenty_null_fits_no_seed_replacement(self):
        x,t,e,n=self.source_data; strata=tuple('ALL' for _ in n); seeds=tuple(range(600,620)); results=[]
        for null_id in range(1,21):
            a=fit_bound_null_source(self.src,x,t,e,n,GENES,self.sp,MAP,1111,strata,seeds,null_id)
            results.append((a.null_id,a.null_receipt_sha256)); self.assertEqual(a.fitted.transform.sha256,self.source.fitted.transform.sha256)
            self.assertTrue(np.isfinite(a.fitted.weights[0]).all())
        self.assertEqual([v[0] for v in results],list(range(1,21))); self.assertEqual(len(set(v[1] for v in results)),20)

if __name__=='__main__': unittest.main(verbosity=2)
