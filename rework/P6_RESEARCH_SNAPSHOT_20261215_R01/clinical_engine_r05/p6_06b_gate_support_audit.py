#!/usr/bin/env python3
"""Read only the pinned, completed 06B evaluation export. No fitting, 06C metrics,
clinical data, or environment changes. Report only gate and utility availability counts.
Use on a trusted system, or upload the original review ZIP for external verification.
"""
import argparse,collections,csv,hashlib,io,json,math,zipfile
from pathlib import Path
EXPECTED_ZIP='73a4e75f12e31bf60b285ce73db626a3267f47cd3bec1c59353de5e9ec6ac097'
FREEZE='5e2b0e7b6b10444347b1f6be6d4f33e659ef8dd8d41e5378d3adfa8c2d8366a3'
LOCK='c7825e6ebf1566b8a01c8a33e0e5093cd21705c2f068ed0f0d4faae7137f944a'
REG='674063e41d347828d56c0e6978047570a719dc810dbaa752915a383eb30135f4'
GRID=[(e,r) for e in (10,29,40) for r in ('R0','R2','R4','R5')]+[(e,r) for e in (80,150) for r in ('R2','R4')]+[(29,'NULL_SOURCE_R2'),(150,'NULL_SOURCE_R2')]
def need(x,s):
    if not x:raise ValueError(s)
def sha(b): return hashlib.sha256(b).hexdigest()
def binomial_tail(n,p,k=10): return sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(k,n+1))
def available(v):
    need(v is None or (type(v) in (int,float) and math.isfinite(v) and 0<=v<=1),'INVALID_UNO_VALUE'); return v is not None

def gate_counts(registry,metrics,cells,*,expected_per_cell=500):
    rows={(r['cell'],r['replicate']):r for r in registry}; need(len(rows)==len(registry),'DUPLICATE_REGISTRY_ROW')
    actual={}; ctr=collections.defaultdict(collections.Counter)
    for obj in metrics:
        r=obj['row']; key=r['cell'],r['replicate']; need(key in rows and rows[key]==r and key not in actual,'METRIC_REGISTRY_MISMATCH');actual[key]=True
        m=obj['metrics']; g=m['confidence_action']; need(g in (None,'M0','POS','NEG'),'INVALID_CONFIDENCE_ACTION')
        c=ctr[r['cell']]; c['planned']+=1
        if g is not None:c['gate_known']+=1
        if g in ('POS','NEG'):c['authorized']+=1
        av=[available(m['uno'][k]) for k in ('M0_TUNED_RIDGE','M1_TRAIN_SIGN')]; u=all(av)
        if u and g is not None:c['joint_available']+=1
        if u and g in ('POS','NEG'):c['authorized_evaluable']+=1
    need(set(actual)==set(rows),'INCOMPLETE_EVALUATION_ROSTER')
    cs={r['cell']:r for r in cells}; need(len(cs)==len(cells) and set(cs)==set(ctr),'CELL_ROSTER_MISMATCH')
    result=[]
    for cell,c in sorted(ctr.items()):
        n=c['planned']; need(n==expected_per_cell,'WRONG_CELL_SIZE'); gc=cs[cell]['gate_coverage']
        need(gc['n']==c['gate_known'] and gc['count']==c['authorized'] and cs[cell]['n_planned']==n,'GATE_SUMMARY_MISMATCH')
        labels={(int(r['events']),r['regime']) for r in registry if r['cell']==cell};need(len(labels)==1,'CELL_LABEL_MISMATCH');e,reg=next(iter(labels))
        p=c['authorized']/n; q=c['authorized_evaluable']/n
        result.append(dict(cell=cell,events=e,regime=reg,planned=n,gate_known=c['gate_known'],authorized=c['authorized'],joint_available=c['joint_available'],authorized_evaluable=c['authorized_evaluable'],authorized_rate_planned=p,authorized_evaluable_rate_planned=q,expected_auth_eval_50=50*q,expected_auth_eval_40=40*q,iid_illustrative_prob_at_least10_of50=binomial_tail(50,q),iid_illustrative_prob_at_least10_of40=binomial_tail(40,q)))
    return result

def audit(path):
    data=Path(path).read_bytes(); need(sha(data)==EXPECTED_ZIP,'HOLD_NOT_PINNED_06B_EVALUATION_ZIP')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        need(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'ZIP_INTEGRITY'); manifest={}
        for l in z.read('SHA256SUMS.txt').decode().splitlines():
            h,n=l.split('  ',1);need(n not in manifest and sha(z.read(n))==h,'INTERNAL_DIGEST');manifest[n]=h
        need(set(manifest)==set(z.namelist())-{'SHA256SUMS.txt'},'ZIP_ROSTER')
        need(manifest['FREEZE.json']==FREEZE and manifest['PREDICTION_LOCK.json']==LOCK and manifest['CANDIDATE_SEED_REGISTRY.tsv']==REG,'FROZEN_INPUT_BINDING')
        su=json.loads(z.read('SUMMARY.json'));need(su['status']=='PASS_06B_SIM_EVALUATION_COMPLETE_REPORT_MISSINGNESS' and su['evaluation_errors']==0 and su['rows']==9000 and su['freeze_sha256']==FREEZE and su['prediction_lock_sha256']==LOCK,'EVALUATION_STATUS')
        registry=list(csv.DictReader(io.StringIO(z.read('CANDIDATE_SEED_REGISTRY.tsv').decode()),delimiter='\t')); need(len(registry)==9000,'REGISTRY_COUNT')
        results=gate_counts(registry,(json.loads(x) for x in z.read('REPLICATE_METRICS.jsonl').splitlines()),json.loads(z.read('CELLS.json')))
        need([(r['events'],r['regime']) for r in results]==GRID,'GRID_MISMATCH')
    return {'status':'PASS_HISTORICAL_GATE_SUPPORT_EVIDENCE_ONLY','evaluation_zip_sha256':EXPECTED_ZIP,'freeze_sha256':FREEZE,'lock_sha256':LOCK,'source_manifest':manifest,'all_cells':results,'primary_10_40':[r for r in results if r['events'] in (10,40) and r['regime'] in ('R0','R2','R4','R5')],'limitations':'Only historical coverage and paired-utility availability, not a clinical probability or conditional harm estimate. IID binomial illustrations ignore CV dependence. No new model fits.'}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    r=audit(args.archive)
    with args.output.open('x') as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    print(r['status'],args.output)
if __name__=='__main__': main()
