#!/usr/bin/env python3
"""Paper 6 R28 metadata audit; no final endpoint, matrix, model or metrics.
Standard library + curl. Full clinical metadata, outcome-blind expression pilot.
"""
import argparse, collections as C, concurrent.futures as F, csv, datetime as dt
import gzip, hashlib, io, json, math, os, pathlib as P, re, shutil, subprocess, sys, tempfile, urllib.parse, zipfile

PREFIX='P6_ICGC_R28_CLINICAL_CROSSWALK_PILOT'
PARENT='P6_ICGC_R28_FULL_INVENTORY_SCHEMA_20261213T042703Z_04ze0xss_review.zip'
PARENT_SHA='95a68d5a663f46ccc6e951c8b85f9ab63859fc6e77bd1ea07748fd4fb44c350e'
BASE='https://object.genomeinformatics.org/icgc25k-open/'
PROJECTS=('PACA-AU','PACA-CA','PACA-CN','OV-AU','OV-CN','PAAD-US','OV-US')
CLIN=('donor','sample','specimen'); EXPR=('exp_array','exp_seq')
TYPES=CLIN+EXPR
KEY_RE=re.compile(r'release_28/data/([A-Z]+-[A-Z]+)/((?:DO)\d+)/(donor|sample|specimen|exp_array|exp_seq)/part-\d+\.gz\Z')
MISSING={'','na','n/a','null','none','unknown','not available','not applicable','not reported','not provided','not specified','-','[not available]','[not applicable]','[not reported]'}
MAX_COMP=8*1024*1024; MAX_RAW=64*1024*1024

def sha(b): return hashlib.sha256(b).hexdigest()
def md5(b): return hashlib.md5(b).hexdigest()
def dump(path,obj): path.write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8')
def tsv(path,rows,fields=None):
    rows=list(rows); fields=fields or list(dict.fromkeys(k for r in rows for k in r)) or ['empty']
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n'); w.writeheader(); w.writerows(rows)
def gunzip(b):
    with gzip.GzipFile(fileobj=io.BytesIO(b)) as f: raw=f.read(MAX_RAW+1)
    if len(raw)>MAX_RAW: raise ValueError('uncompressed size cap exceeded')
    return raw.decode('utf-8',errors='strict')
def missing(v): return v.strip().lower() in MISSING
def number(v):
    try:
        n=float(v); return n if math.isfinite(n) else None
    except (ValueError,TypeError): return None
def numkind(v):
    if missing(v): return 'missing'
    n=number(v)
    if n is None: return 'nonnumeric'
    return 'positive' if n>0 else ('zero' if n==0 else 'negative')
def value_hist(rows,k): return dict(C.Counter(r[k] for r in rows))
def numeric_hist(rows,k): return dict(C.Counter(numkind(r[k]) for r in rows))
def canonical_id(v): return v.strip().upper()

def read_parent(path):
    b=path.read_bytes()
    if sha(b)!=PARENT_SHA: raise ValueError('parent ZIP SHA256 mismatch; use exact reviewed archive')
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        if z.testzip(): raise ValueError('parent ZIP CRC error')
        summary=json.loads(z.read('SUMMARY.json'))
        if summary['status']!='PASS_FULL_INVENTORY_SCHEMA_PILOT_HOLD_ENDPOINT_MAPPING' or not summary['list_complete'] or summary['errors_or_holds']: raise ValueError('parent status invalid')
        rows=list(csv.DictReader(io.StringIO(gzip.decompress(z.read('OBJECT_MANIFEST.tsv.gz')).decode('utf-8')),delimiter='\t'))
        if len(rows)!=29464 or len({r['key'] for r in rows})!=len(rows): raise ValueError('manifest count/uniqueness mismatch')
        headers={t:gunzip(z.read('raw_headers/release_28/headers/'+t+'.tsv.gz')).rstrip('\r\n').split('\t') for t in TYPES}
        if {t:len(h) for t,h in headers.items()}!={'donor':21,'sample':11,'specimen':29,'exp_array':17,'exp_seq':22}: raise ValueError('header width mismatch')
        if any(len(h)!=len(set(h)) for h in headers.values()): raise ValueError('duplicate header name')
        extra={r['key']:r for r in csv.DictReader(io.StringIO(z.read('EXTRA_OBJECT_MANIFEST.tsv').decode()),delimiter='\t')}
        for t in TYPES:
            k='release_28/headers/'+t+'.tsv.gz'; h=z.read('raw_headers/'+k)
            if len(h)!=int(extra[k]['size']) or md5(h)!=extra[k]['etag'].strip('"'): raise ValueError('header hash mismatch '+t)
        pilots={r['key']:r['sha256'] for r in json.loads(z.read('PILOT_FILE_CHECKS.json'))}
    selected=[]
    for r in rows:
        if r['type'] not in TYPES: continue
        m=KEY_RE.fullmatch(r['key'])
        if not m or m.groups()!=(r['project'],r['donor'],r['type']) or r['project'] not in PROJECTS: raise ValueError('bad key '+r['key'])
        r=dict(r,size=int(r['size']),etag=r['etag'].strip('"'))
        if not 0<r['size']<=MAX_COMP or not re.fullmatch('[0-9a-f]{32}',r['etag']): raise ValueError('invalid object size or ETag '+r['key'])
        selected.append(r)
    if sum(r['type'] in CLIN for r in selected)!=5085 or sum(r['type'] in EXPR for r in selected)!=2877: raise ValueError('selected counts mismatch')
    return selected,headers,pilots

def choose(rows):
    groups=C.defaultdict(set)
    for r in rows:
        if r['type'] in EXPR: groups[r['project'],r['type']].add(r['donor'])
    def spread(s):
        s=sorted(s); return {s[i] for i in (0,len(s)//2,len(s)-1)} if s else set()
    picks={(p,t,d) for (p,t),s in groups.items() for d in spread(s)}
    # Explicit cross-platform pilot, chosen from inventory only, before outcome inspection.
    for p in PROJECTS:
        for d in spread(groups[p,'exp_array'] & groups[p,'exp_seq']):
            for t in EXPR: picks.add((p,t,d))
    return sorted(picks),[r for r in rows if r['type'] in CLIN or (r['project'],r['type'],r['donor']) in picks]

def check_bytes(b,r,prior):
    if len(b)!=r['size'] or md5(b)!=r['etag']: raise ValueError('size/ETag mismatch '+r['key'])
    h=sha(b)
    if r['key'] in prior and h!=prior[r['key']]: raise ValueError('prior pilot SHA mismatch '+r['key'])
    return h

def curl(r):
    url=BASE+urllib.parse.quote(r['key'],safe='/')
    p=subprocess.run(['curl','-fsSL','--retry','3','--retry-delay','1','--connect-timeout','20','--max-time','120','--max-filesize',str(r['size']),url],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode: raise RuntimeError('curl %s: %s'%(p.returncode,p.stderr.decode(errors='replace').strip()))
    return p.stdout

def acquire(r,cache,headers,prior,fetch=curl,retain=True):
    path=cache/r['key']; path.parent.mkdir(parents=True,exist_ok=True)
    cached=path.is_file(); b=path.read_bytes() if cached else fetch(r)
    digest=check_bytes(b,r,prior); text=gunzip(b); cols=headers[r['type']]; rows=[]
    for i,line in enumerate(text.splitlines(),1):
        fields=line.split('\t')
        if len(fields)!=len(cols): raise ValueError('field count mismatch %s line %d'%(r['key'],i))
        row=dict(zip(cols,fields))
        if row['icgc_donor_id']!=r['donor'] or row['project_code']!=r['project']: raise ValueError('row donor/project mismatch '+r['key'])
        rows.append(row)
    if not rows: raise ValueError('empty object '+r['key'])
    if not cached:
        # Never overwrite an existing cache entry, even on simultaneous runs.
        fd,name=tempfile.mkstemp(prefix='.part_',dir=path.parent)
        try:
            with os.fdopen(fd,'wb') as f: f.write(b)
            try: os.link(name,path)
            except FileExistsError: check_bytes(path.read_bytes(),r,prior)
        finally: os.unlink(name)
    return rows if retain else [],dict(key=r['key'],project=r['project'],donor=r['donor'],type=r['type'],size=len(b),sha256=digest,etag=r['etag'],rows=len(rows),cached=cached,status='PASS')

def index_rows(rows,k):
    by=C.defaultdict(list)
    for r in rows: by[r['project_code'],r[k]].append(r)
    return by

def one(idx,p,i):
    r=idx.get((p,i),[]); return r[0] if len(r)==1 and not missing(i) else None

def endpoint_stats(rows):
    status=C.defaultdict(list)
    for r in rows: status[r['donor_vital_status']].append(r)
    out={}
    for s,rr in sorted(status.items()):
        a='donor_survival_time'; b='donor_interval_of_last_followup'
        joint=C.Counter(numkind(r[a])+'|'+numkind(r[b]) for r in rr)
        both=C.Counter()
        for r in rr:
            x,y=number(r[a]),number(r[b])
            if x is not None and y is not None and x>=0 and y>=0: both['survival_lt_followup' if x<y else ('equal' if x==y else 'survival_gt_followup')]+=1
        out[s]={'n':len(rr),'survival_time':numeric_hist(rr,a),'last_followup_interval':numeric_hist(rr,b),'joint':dict(joint),'both_nonnegative_comparison':dict(both)}
    return out

def gene_ns(g):
    if missing(g): return 'missing'
    if re.fullmatch(r'ENSG\d+(?:\.\d+)?',g): return 'Ensembl_gene'
    if re.fullmatch(r'ENST\d+(?:\.\d+)?',g): return 'Ensembl_transcript'
    if re.fullmatch(r'\d+',g): return 'numeric_ID'
    if re.fullmatch(r'(?:NM|NR|XM|XR)_\d+(?:\.\d+)?',g): return 'RefSeq_transcript'
    return 'other_unresolved'

def group_profile(rows,idx):
    d,s,sp=idx; by=C.defaultdict(list)
    for r in rows: by[tuple(r[k] for k in ('icgc_sample_id','icgc_specimen_id','analysis_id','gene_model','platform','normalization_algorithm'))].append(r)
    out=[]
    for (sid,pid,aid,gm,pl,norm),rr in sorted(by.items()):
        r=rr[0]; p=r['project_code']; did=r['icgc_donor_id']; sample=one(s,p,sid); spec=one(sp,p,pid)
        match=bool(one(d,p,did) and sample and spec and sample['icgc_donor_id']==did and spec['icgc_donor_id']==did and sample['icgc_specimen_id']==pid and all(x['submitted_sample_id']==sample['submitted_sample_id'] for x in rr))
        genes=[x['gene_id'] for x in rr if not missing(x['gene_id'])]
        fields=[k for k in ('normalized_expression_value','normalized_read_count','raw_read_count') if k in r]
        out.append({'sample_id':sid,'specimen_id':pid,'analysis_id':aid,'gene_model':gm,'platform':pl,'normalization_algorithm':norm,'rows':len(rr),'gene_id_distinct':len(set(genes)),'gene_id_missing':len(rr)-len(genes),'gene_id_duplicate_rows':len(genes)-len(set(genes)),'gene_namespace_distinct':dict(C.Counter(gene_ns(g) for g in set(genes))), 'value_types':{k:numeric_hist(rr,k) for k in fields},'metadata_crosswalk_match':match,'specimen_type':spec['specimen_type'] if spec else None,'tumour_confirmed':spec['tumour_confirmed'] if spec else None,'specimen_interval':spec.get('specimen_interval') if spec else None,'specimen_donor_treatment_type':spec.get('specimen_donor_treatment_type') if spec else None,'assembly_version':value_hist(rr,'assembly_version') if 'assembly_version' in r else {},'reference_sample_type':value_hist(rr,'reference_sample_type')})
    return out

def audit(allclin,expr_groups,manifest,picks,run):
    di=index_rows(allclin['donor'],'icgc_donor_id'); si=index_rows(allclin['sample'],'icgc_sample_id'); spi=index_rows(allclin['specimen'],'icgc_specimen_id'); idx=(di,si,spi)
    issues=C.Counter(); cohorts={}; avail=C.defaultdict(set); submitted=C.defaultdict(set)
    for r in manifest:
        if r['type'] in EXPR: avail[r['project'],r['type']].add(r['donor'])
    for p in PROJECTS:
        clin={t:[r for r in allclin[t] if r['project_code']==p] for t in CLIN}; d=clin['donor']; s=clin['sample']; sp=clin['specimen'];
        for t,ind in zip(CLIN,(di,si,spi)):
            issues[p+'|'+t+'|nonunique_or_blank_id']=sum(len(v) for (pp,i),v in ind.items() if pp==p and (len(v)!=1 or missing(i)))
        for r in d:
            if not missing(r['submitted_donor_id']): submitted[p].add(canonical_id(r['submitted_donor_id']))
        for r in sp:
            a=one(di,p,r['icgc_donor_id'])
            if not a or a['submitted_donor_id']!=r['submitted_donor_id']: issues[p+'|specimen_donor_link']+=1
        for r in s:
            a=one(di,p,r['icgc_donor_id']); b=one(spi,p,r['icgc_specimen_id'])
            if not a or not b or b['icgc_donor_id']!=r['icgc_donor_id'] or a['submitted_donor_id']!=r['submitted_donor_id'] or b['submitted_specimen_id']!=r['submitted_specimen_id']: issues[p+'|sample_specimen_donor_link']+=1
        groups={'ALL':{r['icgc_donor_id'] for r in d},'exp_array':avail[p,'exp_array'],'exp_seq':avail[p,'exp_seq'],'either_expression':avail[p,'exp_array']|avail[p,'exp_seq'],'both_modalities':avail[p,'exp_array']&avail[p,'exp_seq']}
        co={}
        for name,ids in groups.items():
            rr=[r for r in d if r['icgc_donor_id'] in ids]; qq=[r for r in sp if r['icgc_donor_id'] in ids]; ss=[r for r in s if r['icgc_donor_id'] in ids]
            unique=[r for r in rr if one(di,p,r['icgc_donor_id'])]
            death=sum(r['donor_vital_status'].strip().lower()=='deceased' and numkind(r['donor_survival_time'])=='positive' for r in unique)
            alive=sum(r['donor_vital_status'].strip().lower()=='alive' and numkind(r['donor_interval_of_last_followup'])=='positive' for r in unique)
            co[name]={'manifest_donors':len(ids),'unique_donor_rows':len(unique),'raw_endpoint_by_status':endpoint_stats(rr),'tentative_positive_deceased_survival_field':death,'tentative_positive_alive_followup_field':alive,'age_at_diagnosis':numeric_hist(rr,'donor_age_at_diagnosis'),'diagnosis_icd10':value_hist(rr,'donor_diagnosis_icd10'),'specimen_type':value_hist(qq,'specimen_type'),'specimen_histology':value_hist(qq,'tumour_histological_type'),'specimen_interval':numeric_hist(qq,'specimen_interval'),'analyzed_sample_interval':numeric_hist(ss,'analyzed_sample_interval')}
        cohorts[p]=co
    profiles=[]; grouped=C.defaultdict(list)
    for (p,t,d),rows in expr_groups:
        prof=group_profile(rows,idx)
        profiles.append({'project':p,'type':t,'donor':d,'total_rows':len(rows),'groups':prof})
        grouped[p,d,t]=prof
    pairs=[]
    for p,t,d in picks:
        if t!='exp_array' or (p,d,'exp_seq') not in grouped: continue
        a=grouped[p,d,'exp_array']; b=grouped[p,d,'exp_seq']
        pairs.append({'project':p,'donor':d,'shared_verified_sample_ids':len({r['sample_id'] for r in a if r['metadata_crosswalk_match']}&{r['sample_id'] for r in b if r['metadata_crosswalk_match']}),'shared_verified_specimen_ids':len({r['specimen_id'] for r in a if r['metadata_crosswalk_match']}&{r['specimen_id'] for r in b if r['metadata_crosswalk_match']})})
    overlaps=[{'project_a':a,'project_b':b,'exact_normalized_submitted_id_overlap':len(submitted[a]&submitted[b])} for i,a in enumerate(PROJECTS) for b in PROJECTS[i+1:]]
    tcga={p:sum(bool(re.fullmatch(r'TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}',i)) for i in submitted[p]) for p in PROJECTS}
    dump(run/'CLINICAL_AGGREGATES.json',cohorts); dump(run/'CROSSWALK_ISSUES.json',dict(issues)); dump(run/'EXPRESSION_PILOT_PROFILES.json',profiles); dump(run/'PAIRED_PILOT.json',pairs); dump(run/'SUBMITTED_ID_AUDIT.json',{'overlaps':overlaps,'TCGA_donor_barcode_pattern_count':tcga,'warning':'Exact IDs only; cannot establish independence or compare with CDR without external crosswalk.'})
    tsv(run/'ENDPOINT_AVAILABILITY.tsv',[dict(project=p,group=g,manifest_donors=x['manifest_donors'],unique_donor_rows=x['unique_donor_rows'],deceased_positive_survival=x['tentative_positive_deceased_survival_field'],alive_positive_followup=x['tentative_positive_alive_followup_field']) for p,co in cohorts.items() for g,x in co.items()])
    return {'clinical_crosswalk_issue_rows':sum(issues.values()),'expression_pilot_groups':sum(len(x['groups']) for x in profiles),'expression_pilot_groups_unmatched':sum(not y['metadata_crosswalk_match'] for x in profiles for y in x['groups']),'paired_pilot_donors':len(pairs)}

def review(run):
    path=run/(run.name+'_review.zip')
    allowed={'CONFIG.json','SUMMARY.json','FILE_CHECKS.tsv','ERRORS.tsv','CLINICAL_AGGREGATES.json','CROSSWALK_ISSUES.json','EXPRESSION_PILOT_PROFILES.json','PAIRED_PILOT.json','SUBMITTED_ID_AUDIT.json','ENDPOINT_AVAILABILITY.tsv','PILOT_SELECTION.tsv','SCRIPT.py'}
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(allowed):
            if (run/name).is_file(): z.write(run/name,name)
    print('REVIEW_ZIP:',path,flush=True); return path

def run_main(args):
    manifest,headers,prior=read_parent(args.inventory); picks,selected=choose(manifest)
    root=args.output.expanduser(); root.mkdir(parents=True,exist_ok=True)
    run=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=root)); cache=root/('CACHE_'+PARENT_SHA[:16]); cache.mkdir(exist_ok=True)
    shutil.copyfile(__file__,run/'SCRIPT.py'); dump(run/'CONFIG.json',{'parent_sha256':PARENT_SHA,'script_sha256':sha(P.Path(__file__).read_bytes()),'selection':'lexicographic first/middle/last donors per modality; paired first/middle/last from intersection; all parts; fixed before clinical audit','workers':args.workers,'metadata_objects':sum(r['type'] in CLIN for r in selected),'expression_pilot_objects':sum(r['type'] in EXPR for r in selected),'total_compressed_bytes':sum(r['size'] for r in selected),'cache':str(cache),'no_modeling':True,'endpoint_mapping':'HOLD; tentative availability counts only; no imputation or endpoint adjudication','source_documentation':['https://docs.icgc-argo.org/docs/data-access/icgc-25k-data','https://docs.cancergenomicscloud.org/docs/icgc-metadata']})
    tsv(run/'PILOT_SELECTION.tsv',[dict(project=p,type=t,donor=d) for p,t,d in picks]); print('RUN_DIR:',run,flush=True); print('REQUESTED:',len(selected),'objects;',sum(r['size'] for r in selected),'compressed bytes',flush=True)
    checks=[]; errors=[]; clin=C.defaultdict(list); summary={'status':'HOLD_INCOMPLETE','requested_objects':len(selected),'parent_sha256':PARENT_SHA,'no_modeling':True,'endpoint_mapping':'HOLD'}
    try:
        with F.ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks={pool.submit(acquire,r,cache,headers,prior,retain=r['type'] in CLIN):r for r in selected}
            for i,task in enumerate(F.as_completed(tasks),1):
                r=tasks[task]
                try:
                    rr,ch=task.result(); checks.append(ch)
                    if r['type'] in CLIN: clin[r['type']].extend(rr)
                except Exception as e: errors.append({'key':r['key'],'error':str(e)})
                if i%250==0 or i==len(selected): print('PROGRESS',i,'/',len(selected),'PASS',len(checks),'ERROR',len(errors),flush=True)
        if not errors and len(checks)==len(selected):
            local=run/'local_clinical'; local.mkdir()
            for t in CLIN:
                clin[t].sort(key=lambda r:tuple(r[k] for k in headers[t])); tsv(local/(t+'.tsv'),clin[t],headers[t])
            def expression_groups():
                grouped=C.defaultdict(list)
                for r in selected:
                    if r['type'] in EXPR: grouped[r['project'],r['type'],r['donor']].append(r)
                for k,parts in sorted(grouped.items()):
                    rows=[]
                    for r in sorted(parts,key=lambda r:r['key']):
                        rr,_=acquire(r,cache,headers,prior,fetch=lambda _: (_ for _ in ()).throw(ValueError('verified cache object missing')))
                        rows.extend(rr)
                    yield k,rows
            summary.update(audit(clin,expression_groups(),manifest,picks,run))
            summary['status']='PASS_ACQUISITION_AUDIT_HOLD_ENDPOINT_AND_FEATURE_MAPPING' if not summary['clinical_crosswalk_issue_rows'] and not summary['expression_pilot_groups_unmatched'] else 'HOLD_CROSSWALK_REVIEW_REQUIRED'
    except Exception as e: errors.append({'key':'RUN','error':repr(e)}); summary['status']='HOLD_RUN_ERROR'
    finally:
        summary.update({'verified_objects':len(checks),'error_count':len(errors),'clinical_rows':{t:len(clin[t]) for t in CLIN},'raw_payload_excluded_from_review':True})
        if errors and summary['status'].startswith('PASS'): summary['status']='HOLD_RUN_ERROR'
        tsv(run/'FILE_CHECKS.tsv',sorted(checks,key=lambda r:r['key'])); tsv(run/'ERRORS.tsv',sorted(errors,key=lambda r:r['key']),['key','error']); dump(run/'SUMMARY.json',summary); review(run); print('STATUS:',summary['status'],flush=True)
    return 0 if summary['status'].startswith('PASS') else 2


def selftest(parent):
    import unittest
    class Test(unittest.TestCase):
        def test_parent(self):
            m,h,p=read_parent(parent); picks,sel=choose(m); self.assertEqual(len([r for r in sel if r['type'] in CLIN]),5085); self.assertTrue(len(picks)>21); self.assertEqual({(r['project'],r['type'],r['donor']) for r in sel if r['type'] in EXPR},set(picks)); self.assertEqual(len(p),34)
        def test_endpoint(self):
            rows=[{'donor_vital_status':'alive','donor_survival_time':'','donor_interval_of_last_followup':'12'},{'donor_vital_status':'deceased','donor_survival_time':'10','donor_interval_of_last_followup':'0'}]; a=endpoint_stats(rows); self.assertEqual(a['alive']['joint'],{'missing|positive':1}); self.assertEqual(a['deceased']['both_nonnegative_comparison'],{'survival_gt_followup':1})
        def test_numbers(self):
            self.assertEqual([numkind(v) for v in ['','-2','0','1.5','inf','x']],['missing','negative','zero','positive','nonnumeric','nonnumeric'])
        def test_ids(self): self.assertEqual(gene_ns('ENSG0001.2'),'Ensembl_gene'); self.assertEqual(gene_ns('123'),'numeric_ID')
        def test_download_and_cache(self):
            h={'donor':['icgc_donor_id','project_code']}; b=gzip.compress(b'DO1\tPACA-AU\n'); r={'key':'release_28/data/PACA-AU/DO1/donor/part-00000.gz','donor':'DO1','project':'PACA-AU','type':'donor','size':len(b),'etag':md5(b)}
            with tempfile.TemporaryDirectory() as td:
                rr,check=acquire(r,P.Path(td),h,{},lambda _:b); self.assertEqual(len(rr),1); self.assertFalse(check['cached']); self.assertTrue(acquire(r,P.Path(td),h,{},lambda _:self.fail('unexpected network'))[1]['cached'])
                with self.assertRaises(ValueError): acquire(r,P.Path(td),h,{r['key']:'wrong'},lambda _:b)
        def test_bad_payload(self):
            with self.assertRaises(ValueError): check_bytes(b'x',{'size':1,'etag':'bad','key':'x'}, {})
            b=gzip.compress(b'DO2\tPACA-AU\n'); r={'key':'x','donor':'DO1','project':'PACA-AU','type':'donor','size':len(b),'etag':md5(b)}
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(ValueError): acquire(r,P.Path(td),{'donor':['icgc_donor_id','project_code']},{},lambda _:b)
        def test_crosswalk(self):
            r={'project_code':'PACA-AU','icgc_donor_id':'DO1','icgc_specimen_id':'SP1','icgc_sample_id':'SA1','submitted_sample_id':'S1','analysis_id':'A','gene_model':'G','platform':'P','normalization_algorithm':'N','gene_id':'ENSG1','normalized_read_count':'0','raw_read_count':'3','assembly_version':'v','reference_sample_type':'','specimen_type':'Primary tumour - solid tissue','tumour_confirmed':'yes'}
            idx=tuple(index_rows([r],k) for k in ('icgc_donor_id','icgc_sample_id','icgc_specimen_id')); self.assertTrue(group_profile([r,r],idx)[0]['metadata_crosswalk_match']); self.assertEqual(group_profile([r,r],idx)[0]['gene_id_duplicate_rows'],1); self.assertFalse(group_profile([r],(idx[0],{},idx[2]))[0]['metadata_crosswalk_match'])
        def test_audit_aggregate(self):
            _,h,_=read_parent(parent)
            base={'project_code':'PACA-AU','icgc_donor_id':'DO1','icgc_sample_id':'SA1','icgc_specimen_id':'SP1','submitted_donor_id':'P1','submitted_specimen_id':'T1','submitted_sample_id':'S1','donor_vital_status':'deceased','donor_survival_time':'120','specimen_type':'Primary tumour - solid tissue','gene_id':'ENSG1','analysis_id':'A','gene_model':'G','platform':'P','normalization_algorithm':'N','raw_read_count':'2','normalized_read_count':'1'}
            def record(t): return {k:base.get(k,'') for k in h[t]}
            clin={t:[record(t)] for t in CLIN}
            manifest=[{'project':'PACA-AU','type':'exp_seq','donor':'DO1'}]
            with tempfile.TemporaryDirectory() as td:
                path=P.Path(td); summary=audit(clin,[(('PACA-AU','exp_seq','DO1'),[record('exp_seq')])],manifest,[('PACA-AU','exp_seq','DO1')],path)
                self.assertEqual(summary['clinical_crosswalk_issue_rows'],0); self.assertEqual(summary['expression_pilot_groups_unmatched'],0)
                result=json.loads((path/'CLINICAL_AGGREGATES.json').read_text()); self.assertEqual(result['PACA-AU']['exp_seq']['tentative_positive_deceased_survival_field'],1)
                clin['sample'][0]['icgc_specimen_id']='WRONG'; summary=audit(clin,[(('PACA-AU','exp_seq','DO1'),[record('exp_seq')])],manifest,[('PACA-AU','exp_seq','DO1')],path)
                self.assertEqual(summary['clinical_crosswalk_issue_rows'],1); self.assertEqual(summary['expression_pilot_groups_unmatched'],1)
        def test_review_exclusion(self):
            with tempfile.TemporaryDirectory() as td:
                p=P.Path(td); (p/'SUMMARY.json').write_text('{}'); (p/'raw.tsv').write_text('not included'); z=review(p)
                with zipfile.ZipFile(z) as f: self.assertEqual(f.namelist(),['SUMMARY.json'])
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Test)); return 0 if result.wasSuccessful() else 1

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--inventory',type=P.Path,default=P.Path.home()/'Downloads'/PARENT); ap.add_argument('--output',type=P.Path,default=P.Path.home()/'P6_ICGC_R28_CLINICAL_CROSSWALK_RUNS'); ap.add_argument('--workers',type=int,default=8,choices=range(1,13)); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args(); sys.exit(selftest(a.inventory) if a.self_test else run_main(a))
