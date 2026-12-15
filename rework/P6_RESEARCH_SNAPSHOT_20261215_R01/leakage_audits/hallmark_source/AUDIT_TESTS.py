#!/usr/bin/env python3
"""Read-only audit of selected AST nodes, no imports of historical runners or fits."""
import argparse, ast, hashlib, json, tempfile, zipfile, re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

PINS={'02h_audit_module_coverage.py':'d0d012f8ff2fd7e1cb30bf92898779ea23959c523c4002b28a1f4b04585192c8','03b_run_dog2_source_prognostic_gate.py':'dcf332fed4844c8b5076086be2cbbb411b90f30c342c6d0120fcb361def15115','03b_run_dog2_source_prognostic_gate_v2.py':'25fbcc633a9ea5b4450165b4667ddaf462ce17b323b8543464bf29d51d14e79d','04b_freeze_classical_premise_test_implementation.py':'95ea154e9e4e657e27712d23a64f0a20ad4cc0a16c8dbb05e8ad1163ca604c0a'}

def load(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        raw={n:z.read('scripts/'+n) for n in PINS}
        assert all(hashlib.sha256(raw[n]).hexdigest()==h for n,h in PINS.items())
    return {k:ast.parse(v.decode()) for k,v in raw.items()}

def nodes(tree):return {n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
def selected(tree,names,extra=None):
    env={k:globals()[k] for k in ['np','pd','Path','Any','Dict','List','Optional','Sequence','Tuple','StratifiedKFold','re']};env.update(extra or {})
    code=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)]+[nodes(tree)[n] for n in names],type_ignores=[])
    exec(compile(ast.fix_missing_locations(code),'<selected historical definitions>','exec'),env)
    return env

def run(path):
    t=load(path); a=nodes(t['03b_run_dog2_source_prognostic_gate.py']);b=nodes(t['03b_run_dog2_source_prognostic_gate_v2.py']); checks=[]; demonstrations=[]
    def test(name,fn):
        try: fn();checks.append({'name':name,'status':'PASS'})
        except Exception as e:checks.append({'name':name,'status':'FAIL','exception':repr(e)})
    def eq(x,y):np.testing.assert_allclose(x,y,rtol=0,atol=1e-12)
    def require(x):assert x
    def reject(fn):
        try:fn()
        except RuntimeError:return
        raise AssertionError('expected RuntimeError')
    test('v1_v2_identical_38_of_39_definitions',lambda:require(set(a)==set(b) and [k for k in a if ast.dump(a[k])!=ast.dump(b[k])]==['main']))
    env=selected(t['03b_run_dog2_source_prognostic_gate_v2.py'],['HallmarkTransformer','GeneTransformer','stratified_splits']); H=env['HallmarkTransformer'];G=env['GeneTransformer'];S=env['stratified_splits']
    rng=np.random.default_rng(651192); X=rng.normal(size=(48,550));T=rng.normal(size=(12,550));X[:,10::11]=0
    mapping={f'H{i:02d}':np.arange(11*i,11*(i+1)) for i in range(50)}; order=list(mapping)
    h=H(mapping,order,10,1e-12).fit(X); Y=h.transform(T)
    g=G(1e-12).fit(X); Q=g.transform(T)
    def reference():
        valid=[mapping[k][:-1] for k in order];mu=X.mean(0);sd=X.std(0)
        train=np.column_stack([((X[:,i]-mu[i])/sd[i]).mean(1) for i in valid]); raw=np.column_stack([((T[:,i]-mu[i])/sd[i]).mean(1) for i in valid]);eq(Y,(raw-train.mean(0))/train.std(0))
    test('independent_reference_all_50_modules',reference)
    test('source_training_scores_zero_mean',lambda:eq(h.transform(X).mean(0),np.zeros(50)))
    test('source_training_scores_unit_sd',lambda:eq(h.transform(X).std(0),np.ones(50)))
    T2=T.copy();T2[1:]=rng.normal(999,100,size=T2[1:].shape)
    test('other_test_samples_mutation_Hallmark',lambda:eq(h.transform(T2)[0],Y[0]))
    test('single_patient_inference_Hallmark',lambda:eq(h.transform(T[:1]),Y[:1]))
    test('test_row_reordering_Hallmark',lambda:eq(h.transform(T[::-1]),Y[::-1]))
    test('test_only_variable_genes_not_selected',lambda:require(all(len(h.module_valid_indices_[k])==10 and mapping[k][-1] not in h.module_valid_indices_[k] for k in order)))
    Xbad=X.copy();Xbad[:,0]=0
    test('nine_unique_variable_genes_fail',lambda:reject(lambda:H(mapping,order,10,1e-12).fit(Xbad)))
    test('gene_transform_training_only_variance',lambda:require(g.valid_.sum()==500 and not g.valid_[10::11].any()))
    test('other_test_samples_mutation_gene',lambda:eq(g.transform(T2)[0],Q[0]))
    test('single_patient_inference_gene',lambda:eq(g.transform(T[:1]),Q[:1]))
    def split_check():
        event=np.tile([0,1],24);arm=np.repeat(['A','B'],24); splits=S(event,arm,4,12); require(len(splits)==4); require(np.array_equal(np.sort(np.concatenate([te for tr,te in splits])),np.arange(48)))
        for tr,te in splits:require(len(np.intersect1d(tr,te))==0 and set(tr)|set(te)==set(range(48)))
    test('stratified_fold_indices_disjoint_complete',split_check)
    c=selected(t['02h_audit_module_coverage.py'],['parse_gmt','coverage_rows'],{'MIN_MAPPED_GENES':10,'MIN_COVERAGE_FRACTION':0.5,'REACTOME_MIN_SOURCE_GENES':10,'REACTOME_MAX_SOURCE_GENES':500})
    f=selected(t['04b_freeze_classical_premise_test_implementation.py'],['clean','parse_single_gene_symbol','nearest_grid_alpha','parse_gmt'])
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'test.gmt';p.write_text('H\tdesc\t'+'\t'.join(f'G{i}' for i in range(20))+'\tg0\n')
        m=c['parse_gmt'](p,'HALLMARK');r=c['coverage_rows'](m,{'half':{f'G{i}' for i in range(10)},'below':{f'G{i}' for i in range(9)}})
        test('02h_structural_coverage_half_and_minimum',lambda:require(r[0]['mapped_gene_count']==10 and r[0]['technical_eligibility_pass'] and not r[1]['technical_eligibility_pass']))
        test('02h_deduplicates_gene_symbols_within_GMT',lambda:require(m.iloc[0].source_gene_count==20))
    parse=f['parse_single_gene_symbol'];test('04b_rejects_ambiguous_probe_symbols',lambda:require(parse('A /// B')==('','MULTI_SYMBOL')))
    test('04b_deduplicates_equivalent_symbols',lambda:require(parse('A /// a')==('A','UNIQUE_SYMBOL')))
    test('04b_alpha_log_median_stronger_tie',lambda:require(f['nearest_grid_alpha'](np.array([1.,100.]),np.array([1.,100.]))[0]==100.))
    # Reproducible edge cases; these are not tests of the real mapping or outcomes.
    dm={'H':np.zeros(10,dtype=int)}; dh=H(dm,['H'],10,1e-12).fit(X)
    demonstrations.append({'finding':'duplicate_gene_indices_can_satisfy_minimum','unique_genes':1,'counted_indices':int(len(dh.module_valid_indices_['H'])),'historical_data_affected':'UNKNOWN'})
    const=np.column_stack([X[:,0]]*5+[-X[:,0]]*5); ch=H({'H':np.arange(10)},['H'],10,1e-12).fit(const); ct=ch.transform(np.ones((1,10)))
    demonstrations.append({'finding':'constant_training_module_sd_set_to_one_not_forced_zero_on_test','training_module_sd_used':float(ch.module_sd_[0]),'test_value':float(ct[0,0]),'historical_data_affected':'UNKNOWN'})
    return {'status':'PASS_LIMITED_SYNTHETIC_SOURCE_TRANSFORM_AUDIT' if all(c['status']=='PASS' for c in checks) else 'HOLD','checks':checks,'edge_case_demonstrations':demonstrations,'input_sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'source_sha256':PINS,'scope':'AST extraction only; no source data, Cox model fitting, metrics, or network. Edge cases are synthetic; no evidence of occurrence in historical data.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');a=p.parse_args();r=run(a.archive);print(json.dumps(r,indent=2));raise SystemExit(0 if r['status'].startswith('PASS') else 2)
