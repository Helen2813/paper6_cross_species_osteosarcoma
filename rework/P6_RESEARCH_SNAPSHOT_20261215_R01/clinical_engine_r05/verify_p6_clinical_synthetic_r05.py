#!/usr/bin/env python3
"""Independent checks of stored R05 synthetic-only evidence. No model fitting."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import collections,csv,hashlib,json,statistics,sys,zipfile
import p6_clinical_prediction_lock_candidate as L
import p6_clinical_core as C
import p6_clinical_synthetic_runner_r05 as R

def check(root,parent):
    report={}; allpairs=[]; pilots=[]; screen_index={}; timings=[]; geometries=collections.Counter(); source_fit_failures=0
    with zipfile.ZipFile(parent) as z:
        assert z.testzip() is None
        for n in z.namelist():assert (root/n).read_bytes()==z.read(n),n
        report['parent_members_byte_equal']=len(z.namelist())
    for target,disease,n,E in R.COUNTS:
        folder=root/f'R05_{target}'; source_names=sorted(a[0] for a in R.COUNTS if a[1]==disease and a[0]!=target)
        rows=[];parent_sources=None;parent_fits=None
        for reg in R.REGIMES:
            s=L.read(folder/f'SCREEN_{target}_{reg}.json'); assert s['synthetic'] is True
            assert set(s['source_hashes'])==set(source_names)==set(s['fitted_hashes'])
            if parent_sources is None:parent_sources=s['source_hashes'];parent_fits=s['fitted_hashes']
            assert s['source_hashes']==parent_sources and s['fitted_hashes']==parent_fits
            source_fit_failures+=len(s['source_failures']); k={(q['source'],q['rep'],q['fold'],q['budget']) for q in s['rows']};assert len(k)==len(s['rows'])==len(source_names)*100
            assert k=={(x,r,f,b) for x in source_names for r in range(10) for f in range(5) for b in (10,40)}
            for q in s['rows']:
                assert (q['regime'],q['target'])==(reg,target)
                g=q['gate'];assert g is None or (g['action'] in ('POS','NEG','M0') and g['nperm']==999)
                if g is not None and g['action']!='M0':assert g['action']==g['forced'] and g['p']<=.05
                assert (g is None)==bool(q['failure']);geometries[q['geometry_status']]+=1
                screen_index[(reg,target,q['source'],q['rep'],q['fold'],q['budget'])]=q;rows.append(q)
        # Recompute directly from every row, not using runner's summarize().
        table=[]
        for reg in R.REGIMES:
            for source in source_names:
                q={(v['rep'],v['fold'],v['budget']):v for v in rows if v['regime']==reg and v['source']==source}
                reps=[r for r in range(10) if all(q[r,f,b]['gate'] is not None and q[r,f,b]['geometry_supported'] for f in range(5) for b in (10,40))]
                def count(b,strict):return sum(v['gate'] is not None and v['gate']['action']!='M0' and k[2]==b and (not strict or k[0] in reps) for k,v in q.items())
                v={'regime':reg,'target':target,'source':source,'complete_reps_geometry':len(reps),'authorized_10':count(10,False),'authorized_40':count(40,False),'strict_auth_upper_10':count(10,True),'strict_auth_upper_40':count(40,True),'gate_unknown':sum(v['gate'] is None for v in q.values())}
                v['necessary_support_pass']=len(reps)>=8 and min(v['strict_auth_upper_10'],v['strict_auth_upper_40'])>=10;table.append(v)
        assert table==L.read(folder/'SCREEN_SUMMARY.json');allpairs.extend(table)
        pr=L.read(folder/f'PILOT_{target}/PILOT_RECEIPT.json');d=folder/f'PILOT_{target}/locked';lk,plan=L.verify_lock(d,pr['prediction_lock_sha256'],**pr['bindings'])
        expected={(b,'SINGLE',(s,),None) for b in C.BUDGETS for s in source_names}|{(b,'ENSEMBLE',tuple(source_names),None) for b in C.BUDGETS}
        if target=='PAN1':expected|={(10,'NULL',('PAN2',),i) for i in range(1,21)}
        assert {(p['budget'],p['arm'],tuple(p['sources']),p['null_id']) for p in plan.values()}==expected
        assert all((p['rep'],p['fold'])==(0,0) for p in plan.values());assert len(plan)==pr['task_count'];ncomplete=0
        for k,p in plan.items():
            record=L.read(d/(k+'.json'));ncomplete+=len(record['predictions'])==6
            if not p['budget_ids']:assert not record['predictions'] and record['gate'] is None
            if p['arm']=='SINGLE' and p['budget'] in (10,40):
                s=screen_index[('R2',target,p['sources'][0],0,0,p['budget'])]['gate']; g=record['gate'];assert s is not None and g is not None;assert all(g[k]==v for k,v in s.items()), (target,p['sources'],p['budget'],g,s);report['gate_screen_vs_actual_fit_matches']=report.get('gate_screen_vs_actual_fit_matches',0)+1
        assert ncomplete==pr['complete_predictions'];assert pr['clinical_authorization'] is False;pilots.append(pr)
    assert len(screen_index)==12800 and len(allpairs)==128 and source_fit_failures==0
    report.update(screen_decisions=len(screen_index),screen_worlds=36,screen_pairs_per_regime=32,gate_unknown=sum(x['gate_unknown'] for x in allpairs),candidate_geometry=dict(geometries),prediction_locks_verified=len(pilots),pilot_planned=sum(x['task_count'] for x in pilots),pilot_complete=sum(x['complete_predictions'] for x in pilots),pilot_null=sum(x['null_count'] for x in pilots),pilot_statuses=dict(collections.Counter(x['status'] for x in pilots)),by_regime={})
    for reg in R.REGIMES:
        a=[x for x in allpairs if x['regime']==reg];by=collections.defaultdict(list)
        for x in a:by[x['target']].append(x)
        report['by_regime'][reg]={'pairs_pass_necessary':sum(x['necessary_support_pass'] for x in a),'targets_pass_all_sources_necessary':sum(all(x['necessary_support_pass'] for x in v) for v in by.values()),'median_auth_10':statistics.median(x['authorized_10'] for x in a),'median_auth_40':statistics.median(x['authorized_40'] for x in a),'auth_10':sum(x['authorized_10'] for x in a),'auth_40':sum(x['authorized_40'] for x in a),'denominator_per_budget':1600}
    for kind in ('baseline','arm','null_source'):
        a=[t for p in pilots for t in p['timings'] if t['kind']==kind];b=[t['seconds'] for t in a if t['status']=='PASS'];report[kind]={'planned':len(a),'statuses':dict(collections.Counter(x['status'] for x in a)),'median_success_seconds':statistics.median(b),'mean_success_seconds':statistics.mean(b)}
    return report,allpairs
if __name__=='__main__':
    root=Path(__file__).resolve().parent;result,table=check(root,Path(sys.argv[1]));print(json.dumps(result,indent=2));L.write_new(root/'R05_VERIFIED_SUMMARY.json',result)
    with (root/'R05_SCREEN_ALL_PAIRS.tsv').open('x') as f:w=csv.DictWriter(f,fieldnames=list(table[0]),delimiter='\t');w.writeheader();w.writerows(table)
