#!/usr/bin/env python3
"""Paper 6 ICGC R28 full expression QC. Standard library + curl.
Full expression acquisition for three new candidate cohorts; no final endpoints,
no harmonization, no model or performance metrics.
"""
import argparse, collections as C, concurrent.futures as F, csv, datetime as dt
import gzip, hashlib, io, itertools, json, math, os, pathlib as P, re, shutil, subprocess, sys, tempfile, urllib.parse, zipfile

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

# Full candidate-expression audit, r01. Previous acquisition primitives above are
# reproduced from the SHA-verified clinical pilot script. No model or endpoint lock.
PREFIX='P6_ICGC_R28_FULL_EXPRESSION_QC_R02_REPAIR'
FAILED='P6_ICGC_R28_FULL_EXPRESSION_QC_20261213T144426Z_mi92uggm_review.zip'
FAILED_SHA='856589cfaecc98314edcb92adce1525035bfa61331745ab29af618434a13f8c7'
TARGET='release_28/data/PACA-CA/DO230463/exp_seq/part-00004.gz'
TARGET_RAW_MAX=512*1024*1024
TARGET_LINE_MAX=1024*1024
TARGET_GROUP_MAX=256
GROUP_KEYS=('icgc_sample_id','icgc_specimen_id','analysis_id','gene_model','platform','normalization_algorithm','assembly_version')
CLINICAL='P6_ICGC_R28_CLINICAL_CROSSWALK_PILOT_20261213T044833Z_cgnflr4d_review.zip'
CLINICAL_SHA='e9848a60038f31702c6e4904ea93c0df4a3024c147346981530b87404dc711e9'
CANDIDATES=('PACA-AU','PACA-CA','OV-AU')
PRIMARY_TYPES={'Primary tumour - solid tissue','Primary tumour - other'}
STATUS_PASS='PASS_FULL_EXPRESSION_AUDIT_HOLD_ENDPOINT_FEATURE_MAPPING'


def frozen_inputs(inventory, clinical):
    manifest,headers,prior=read_parent(inventory)
    picks,prev=choose(manifest)
    b=clinical.read_bytes()
    if sha(b)!=CLINICAL_SHA: raise ValueError('clinical ZIP SHA256 mismatch; exact reviewed archive required')
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        if z.testzip(): raise ValueError('clinical ZIP CRC error')
        s=json.loads(z.read('SUMMARY.json')); c=json.loads(z.read('CONFIG.json'))
        if s['status']!='PASS_ACQUISITION_AUDIT_HOLD_ENDPOINT_AND_FEATURE_MAPPING' or s['parent_sha256']!=PARENT_SHA or s['error_count']!=0: raise ValueError('clinical parent status invalid')
        if sha(z.read('SCRIPT.py'))!=c['script_sha256']: raise ValueError('clinical parent script SHA mismatch')
        checks=list(csv.DictReader(io.StringIO(z.read('FILE_CHECKS.tsv').decode()),delimiter='\t'))
    lookup={r['key']:r for r in checks}
    if len(checks)!=5131 or len(lookup)!=5131 or set(lookup)!={r['key'] for r in prev}: raise ValueError('clinical object set mismatch')
    for r in prev:
        q=lookup[r['key']]
        if q['status']!='PASS' or not re.fullmatch('[0-9a-f]{64}',q['sha256']) or any(str(r[k])!=q[k] for k in ('size','etag','project','donor','type')): raise ValueError('prior object check mismatch '+r['key'])
        if r['key'] in prior and prior[r['key']]!=q['sha256']: raise ValueError('prior SHA conflict '+r['key'])
        prior[r['key']]=q['sha256']
    clin=[r for r in manifest if r['type'] in CLIN]
    expr=[r for r in manifest if r['project'] in CANDIDATES and r['type'] in EXPR]
    if len(clin)!=5085 or len(expr)!=1237 or sum(r['size'] for r in expr)!=404758471: raise ValueError('frozen candidate inventory mismatch')
    if len({(r['project'],r['donor']) for r in expr})!=610: raise ValueError('candidate donor count mismatch')
    return headers,prior,clin,expr


def get_object(r,old,new,headers,prior,fetch=curl):
    # Preserve previous run cache: reuse read-only; new objects go to a new cache.
    where=old if (old/r['key']).is_file() else new
    return acquire(r,where,headers,prior,fetch=fetch)


def literal_namespace(g):
    if re.fullmatch(r'ILMN_\d+',g,re.I): return 'Illumina_probe'
    if re.fullmatch(r'[^|]+\|\d+',g): return 'symbol_pipe_numeric'
    if re.fullmatch(r'(?:NP|XP|YP|WP)_\d+(?:\.\d+)?',g): return 'RefSeq_protein'
    return gene_ns(g)


def make_index(clin):
    idx=tuple(index_rows(clin[t],k) for t,k in [('donor','icgc_donor_id'),('sample','icgc_sample_id'),('specimen','icgc_specimen_id')])
    if any(len(v)!=1 or missing(k[1]) for table in idx for k,v in table.items()): raise ValueError('clinical ID uniqueness failed')
    d,s,sp=idx
    for r in clin['sample']:
        p=r['project_code']; did=r['icgc_donor_id']; spec=one(sp,p,r['icgc_specimen_id']); donor=one(d,p,did)
        if not (donor and spec and spec['icgc_donor_id']==did and r['submitted_donor_id']==donor['submitted_donor_id']==spec['submitted_donor_id'] and r['submitted_specimen_id']==spec['submitted_specimen_id']): raise ValueError('clinical submitted-ID crosswalk mismatch '+p+'/'+r['icgc_sample_id'])
    for r in clin['specimen']:
        donor=one(d,r['project_code'],r['icgc_donor_id'])
        if not donor or donor['submitted_donor_id']!=r['submitted_donor_id']: raise ValueError('specimen donor crosswalk mismatch '+r['icgc_specimen_id'])
    return idx


def endpoint(d):
    if not d: return 'missing_donor'
    status=d['donor_vital_status'].strip().lower(); a=d['donor_survival_time']; b=d['donor_interval_of_last_followup']; x=number(a); y=number(b)
    if status=='deceased':
        if numkind(a)!='positive': return 'death_time_'+numkind(a)
        if y is not None and y>=0 and y>x: return 'death_positive_followup_after_death'
        return 'death_positive'
    if status=='alive':
        if numkind(b)!='positive': return 'alive_followup_'+numkind(b)
        if x is not None and x>=0 and x!=y: return 'alive_positive_conflicting_times'
        return 'alive_positive'
    return 'unknown_vital_status'


def hash_ids(ids):
    return sha(('\n'.join(sorted(ids))+'\n').encode('utf-8'))


def profiles(rows,idx,project,modality,donor):
    d,s,sp=idx; groups=C.defaultdict(list)
    groupkeys=('icgc_sample_id','icgc_specimen_id','analysis_id','gene_model','platform','normalization_algorithm','assembly_version')
    for r in rows: groups[tuple(r.get(k,'') for k in groupkeys)].append(r)
    out=[]
    for key,rr in sorted(groups.items()):
        sid,pid,aid,gm,platform,norm,assembly=key
        sample=one(s,project,sid); spec=one(sp,project,pid); dr=one(d,project,donor)
        match=bool(sample and spec and dr and sample['icgc_donor_id']==donor==spec['icgc_donor_id'] and sample['icgc_specimen_id']==pid and all(r['submitted_sample_id']==sample['submitted_sample_id'] for r in rr))
        field='normalized_expression_value' if modality=='exp_array' else 'normalized_read_count'
        fields=[field]+(['raw_read_count'] if modality=='exp_seq' else [])
        by=C.defaultdict(list); invalid_gene=0; vals={f:C.Counter() for f in fields}; raw_int=C.Counter()
        for r in rr:
            g=r['gene_id']; v=tuple(r[f] for f in fields)
            for f,x in zip(fields,v): vals[f][numkind(x)]+=1
            if modality=='exp_seq':
                x=number(r['raw_read_count']); raw_int['nonfinite_or_missing' if x is None or missing(r['raw_read_count']) else ('negative' if x<0 else ('integer' if x.is_integer() else 'fractional'))]+=1
            if missing(g): invalid_gene+=1
            else: by[g].append(v)
        genes=set(by); good=set(); dup_same=dup_conflict=dup_norm_conflict=0; dup_examples=[]
        def canon(v):
            n=number(v); return ('num',n) if n is not None and not missing(v) else ('text',v)
        for g,vs in by.items():
            if len(vs)==1:
                x=number(vs[0][0]);
                if x is not None and not missing(vs[0][0]) and (modality=='exp_array' or x>=0): good.add(g)
            else:
                vv={tuple(canon(x) for x in v) for v in vs}
                if len(vv)==1: dup_same+=1
                else: dup_conflict+=1
                if len({v[0] for v in vv})>1: dup_norm_conflict+=1
                if len(dup_examples)<8: dup_examples.append(g)
        stype=spec['specimen_type'] if spec else ''
        meta={'project':project,'type':modality,'donor':donor,'sample_id':sid,'specimen_id':pid,'analysis_id':aid,'gene_model':gm,'platform':platform,'normalization':norm,'assembly':assembly,'crosswalk_ok':match,'specimen_type':stype,'primary_label':stype in PRIMARY_TYPES,'tumour_confirmed':spec['tumour_confirmed'] if spec else '', 'histology':spec['tumour_histological_type'] if spec else '', 'specimen_interval_kind':numkind(spec['specimen_interval']) if spec else 'missing','specimen_interval_raw':spec['specimen_interval'] if spec else '', 'analyzed_sample_interval_raw':sample['analyzed_sample_interval'] if sample else '', 'specimen_type_other':spec['specimen_type_other'] if spec else '', 'treatment':spec['specimen_donor_treatment_type'] if spec else '', 'age_kind':numkind(dr['donor_age_at_diagnosis']) if dr else 'missing','diagnosis_icd10':dr['donor_diagnosis_icd10'] if dr else '', 'endpoint_flag':endpoint(dr),'study_specimen':spec['study_specimen_involved_in'] if spec else '', 'study_sample':sample['study'] if sample else '', 'cellularity_kind':numkind(sample['percentage_cellularity']) if sample else 'missing','reference_sample_types':dict(C.Counter(r.get('reference_sample_type','') for r in rr)), 'repository_types':dict(C.Counter(r.get('raw_data_repository','') for r in rr)), 'rows':len(rr),'literal_ids':len(genes),'missing_id_rows':invalid_gene,'duplicate_id_rows':len(rr)-invalid_gene-len(genes),'duplicate_ids_same_values':dup_same,'duplicate_ids_conflicting_values':dup_conflict,'duplicate_ids_conflicting_normalized':dup_norm_conflict,'duplicate_id_examples':sorted(dup_examples),'unique_valid_normalized_ids':len(good),'id_namespace':dict(C.Counter(literal_namespace(g) for g in genes)),'numeric_values':{k:dict(v) for k,v in vals.items()},'raw_count_integrality':dict(raw_int),'literal_id_sha256':hash_ids(genes),'unique_valid_normalized_sha256':hash_ids(good)}
        out.append((meta,genes,good))
    if not out: raise ValueError('empty donor expression group')
    return out


def stratum(m): return tuple(m[k] for k in ('project','type','platform','gene_model','normalization','assembly'))


def donor_counts(ms):
    d={m['donor']:m['endpoint_flag'] for m in ms}; return {'donors':len(d),'endpoint_flag_by_donor':dict(C.Counter(d.values()))}


def timing_range(ms,key):
    v=[number(m[key]) for m in ms if not missing(m[key]) and number(m[key]) is not None]; v.sort()
    return {'n_numeric_groups':len(v),'min':v[0] if v else None,'median':(v[(len(v)-1)//2]+v[len(v)//2])/2 if v else None,'max':v[-1] if v else None}

def aggregate(ms):
    if not ms: return {'groups':0,'donors':0}
    primary=[m for m in ms if m['crosswalk_ok'] and m['primary_label']]; strict=[m for m in primary if m['tumour_confirmed'].lower()=='yes']; by=C.Counter(m['donor'] for m in primary)
    return {'groups':len(ms),**donor_counts(ms),'primary_label_groups':len(primary),'primary_label':donor_counts(primary),'primary_label_and_confirmed_yes':donor_counts(strict),'primary_solid_label':donor_counts([m for m in primary if m['specimen_type']=='Primary tumour - solid tissue']),'primary_other_label':donor_counts([m for m in primary if m['specimen_type']=='Primary tumour - other']),'analysis_identity_split_groups':sum(v>1 for v in C.Counter((m['donor'],m['sample_id'],m['specimen_id'],m['type'],m['analysis_id']) for m in ms).values()),'primary_multiple_groups_donors':sum(v>1 for v in by.values()),'unmatched_groups':sum(not m['crosswalk_ok'] for m in ms),'groups_with_duplicate_ids':sum(m['duplicate_id_rows']>0 for m in ms),'groups_with_conflicting_normalized_ids':sum(m['duplicate_ids_conflicting_normalized']>0 for m in ms),'groups_with_missing_ids':sum(m['missing_id_rows']>0 for m in ms),'histology_primary_groups':dict(C.Counter(m['histology'] for m in primary)),'tumour_confirmation_primary_groups':dict(C.Counter(m['tumour_confirmed'] for m in primary)),'specimen_interval_primary_groups':dict(C.Counter(m['specimen_interval_kind'] for m in primary)),'treatment_primary_groups':dict(C.Counter(m['treatment'] for m in primary)), 'specimen_interval_numeric_range_primary_groups':timing_range(primary,'specimen_interval_raw'),'analyzed_sample_interval_numeric_range_primary_groups':timing_range(primary,'analyzed_sample_interval_raw'),'study_specimen_primary_groups':dict(C.Counter(m['study_specimen'] for m in primary)),'study_sample_primary_groups':dict(C.Counter(m['study_sample'] for m in primary)),'diagnosis_primary_donors':dict(C.Counter({m['donor']:m['diagnosis_icd10'] for m in primary}.values())),'age_primary_donors':dict(C.Counter({m['donor']:m['age_kind'] for m in primary}.values())),'specimen_type_groups':dict(C.Counter(m['specimen_type'] for m in ms)),'raw_count_integrality_total':dict(sum((C.Counter(m['raw_count_integrality']) for m in ms),C.Counter())), 'numeric_values_total':{f:dict(sum((C.Counter(m['numeric_values'].get(f,{})) for m in ms),C.Counter())) for f in sorted({f for m in ms for f in m['numeric_values']})},'reference_sample_types_total':dict(sum((C.Counter(m['reference_sample_types']) for m in ms),C.Counter())), 'repository_types_total':dict(sum((C.Counter(m['repository_types']) for m in ms),C.Counter())),'literal_id_count_range':[min(m['literal_ids'] for m in ms),max(m['literal_ids'] for m in ms)],'unique_valid_normalized_range':[min(m['unique_valid_normalized_ids'] for m in ms),max(m['unique_valid_normalized_ids'] for m in ms)],'unique_literal_sets':len({m['literal_id_sha256'] for m in ms})}


def paired(ms):
    by=C.defaultdict(lambda:C.defaultdict(list))
    for m in ms:
        if m['project']=='PACA-AU' and m['crosswalk_ok']: by[m['donor']][m['type']].append(m)
    results=[]
    for donor,rr in sorted(by.items()):
        if not all(rr[t] for t in EXPR): continue
        aa,bb=rr['exp_array'],rr['exp_seq']; same={(a['sample_id'],a['specimen_id']) for a in aa for b in bb if a['sample_id']==b['sample_id'] and a['specimen_id']==b['specimen_id']}; primary={(a['sample_id'],a['specimen_id']) for a in aa for b in bb if a['primary_label'] and b['primary_label'] and a['sample_id']==b['sample_id'] and a['specimen_id']==b['specimen_id']}; spec={a['specimen_id'] for a in aa for b in bb if a['specimen_id']==b['specimen_id']}; results.append({'donor':donor,'shared_samples':len(same),'shared_specimens':len(spec),'shared_primary_samples':len(primary),'endpoint_flag':aa[0]['endpoint_flag']})
    return results


class FeatureCounts:
    def __init__(self): self.total=0; self.ids=C.Counter(); self.good=C.Counter()
    def add(self,ids,good): self.total+=1; self.ids.update(ids); self.good.update(good)
    def summary(self): return {'groups':self.total,'literal_union':len(self.ids),'literal_intersection':sum(v==self.total for v in self.ids.values()),'unique_valid_normalized_union':len(self.good),'unique_valid_normalized_intersection':sum(v==self.total for v in self.good.values()),'id_namespace':dict(C.Counter(literal_namespace(g) for g in self.ids)),'id_examples':{n:sorted(g for g in self.ids if literal_namespace(g)==n)[:8] for n in {literal_namespace(g) for g in self.ids}}}


def write_feature_catalog(run,counts):
    keys=sorted(counts); summary=[]
    with gzip.open(run/'FEATURE_CATALOG.tsv.gz','wt',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n'); w.writerow(['stratum_id','subset','literal_feature_id','groups_present','groups_unique_valid_normalized','groups_total'])
        for i,(k,subset) in enumerate(keys,1):
            c=counts[k,subset]; sid=f'S{i:03d}'; summary.append(dict(stratum_id=sid,subset=subset,project=k[0],type=k[1],platform=k[2],gene_model=k[3],normalization=k[4],assembly=k[5],**c.summary()))
            for g in sorted(c.ids): w.writerow([sid,subset,g,c.ids[g],c.good[g],c.total])
    dump(run/'FEATURE_STRATA.json',summary)
    pairs=[]
    for i,(ka,sa) in enumerate(keys):
        if sa!='primary_label': continue
        a=counts[ka,sa]; ga={g for g,v in a.good.items() if v==a.total}
        for kb,sb in keys[i+1:]:
            if sb!='primary_label': continue
            b=counts[kb,sb]; gb={g for g,v in b.good.items() if v==b.total}; pairs.append({'stratum_a':list(ka),'stratum_b':list(kb),'literal_unique_valid_intersection_a':len(ga),'literal_unique_valid_intersection_b':len(gb),'literal_overlap':len(ga&gb),'literal_jaccard':len(ga&gb)/len(ga|gb) if ga|gb else None,'warning':'exact string only; not an orthology or gene-ID mapping'})
    dump(run/'LITERAL_FEATURE_OVERLAP.json',pairs)


def make_review(run):
    allowed=['SCRIPT.py','CONFIG.json','SUMMARY.json','FILE_CHECKS.tsv','ERRORS.tsv','COHORT_AUDIT.json','PLATFORM_AUDIT.json','PAIRED_AUDIT.json','FEATURE_CATALOG.tsv.gz','FEATURE_STRATA.json','LITERAL_FEATURE_OVERLAP.json','REPAIR_TARGET.json']
    zpath=run/(run.name+'_review.zip')
    with zipfile.ZipFile(zpath,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n in allowed:
            if (run/n).is_file(): z.write(run/n,n)
    print('REVIEW_ZIP:',zpath,flush=True); return zpath


def verify_failed(path,clin,expr,prior):
    b=path.read_bytes()
    if sha(b)!=FAILED_SHA: raise ValueError('r01 HOLD review SHA256 mismatch; exact reviewed archive required')
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        if z.testzip(): raise ValueError('r01 HOLD ZIP CRC error')
        s=json.loads(z.read('SUMMARY.json')); c=json.loads(z.read('CONFIG.json'))
        if s['status']!='HOLD_INCOMPLETE_OR_VALIDATION' or s['verified_clinical']!=5085 or s['verified_expression']!=1236 or s['errors']!=2 or s['inventory_sha256']!=PARENT_SHA or s['clinical_review_sha256']!=CLINICAL_SHA: raise ValueError('unexpected r01 HOLD status')
        if sha(z.read('SCRIPT.py'))!=c['script_sha256'] or c['script_sha256']!='fc9a80cadc999e0c6e6946be5fd28429b7efd74020e5a10631df886dd236674c': raise ValueError('r01 script identity mismatch')
        old=list(csv.DictReader(io.StringIO(z.read('FILE_CHECKS.tsv').decode()),delimiter='\t'))
        errors=list(csv.DictReader(io.StringIO(z.read('ERRORS.tsv').decode()),delimiter='\t'))
    if errors!=[{'key':'PACA-CA/exp_seq/DO230463','error':"ValueError('uncompressed size cap exceeded')"},{'key':'RUN','error':"ValueError('expression audit incomplete; no complete aggregates emitted')"}]: raise ValueError('unexpected r01 error details')
    expected={r['key']:r for r in clin+expr}; observed={r['key']:r for r in old}
    if len(old)!=6321 or len(observed)!=len(old) or set(observed)!=set(expected)-{TARGET}: raise ValueError('r01 checked object set mismatch')
    if [r['key'] for r in expr if r['project']=='PACA-CA' and r['donor']=='DO230463' and r['type']=='exp_seq']!=[TARGET]: raise ValueError('target is not a single-part donor group')
    rows={}
    for k,v in observed.items():
        if v['status']!='PASS' or not re.fullmatch('[0-9a-f]{64}',v['sha256']) or any(str(expected[k][f])!=v[f] for f in ('size','etag','project','donor','type')) or int(v['rows'])<1: raise ValueError('r01 check mismatch '+k)
        if k in prior and prior[k]!=v['sha256']: raise ValueError('r01 SHA conflict '+k)
        prior[k]=v['sha256']; rows[k]=int(v['rows'])
    return rows


def stream_profile(rr,idx,project,modality,donor):
    # Reproduce the r01 profile() statistics, without retaining all row dicts.
    rr=iter(rr); first=next(rr); meta,_,_=profiles([first],idx,project,modality,donor)[0]
    fields=['normalized_read_count','raw_read_count'] if modality=='exp_seq' else ['normalized_expression_value']
    vals={f:C.Counter() for f in fields}; raw_int=C.Counter(); refs=C.Counter(); repos=C.Counter(); by={}; invalid=0; n=0; match=meta['crosswalk_ok']
    def canon(v):
        x=number(v); return ('num',x) if x is not None and not missing(v) else ('text',v)
    for r in itertools.chain((first,),rr):
        n+=1; match=match and r['submitted_sample_id']==first['submitted_sample_id']; refs[r.get('reference_sample_type','')]+=1; repos[r.get('raw_data_repository','')]+=1
        g=r['gene_id']; v=tuple(r[f] for f in fields)
        for f,x in zip(fields,v): vals[f][numkind(x)]+=1
        if modality=='exp_seq':
            x=number(r['raw_read_count']); raw_int['nonfinite_or_missing' if x is None or missing(r['raw_read_count']) else ('negative' if x<0 else ('integer' if x.is_integer() else 'fractional'))]+=1
        if missing(g): invalid+=1; continue
        vv=tuple(canon(x) for x in v); a=by.get(g)
        if a is None:
            x=number(v[0]); valid=x is not None and not missing(v[0]) and (modality=='exp_array' or x>=0)
            by[g]=[vv,1,False,False,valid]
        else:
            a[1]+=1; a[2]=a[2] or a[0]!=vv; a[3]=a[3] or a[0][0]!=vv[0]
    genes=set(by); good=set(); same=conflict=norm_conflict=0; examples=[]
    for g,(_,n_g,cf,ncf,valid) in by.items():
        if n_g==1:
            if valid: good.add(g)
        else:
            if cf: conflict+=1
            else: same+=1
            if ncf: norm_conflict+=1
            if len(examples)<8: examples.append(g)
    meta.update(crosswalk_ok=match,reference_sample_types=dict(refs),repository_types=dict(repos),rows=n,literal_ids=len(genes),missing_id_rows=invalid,duplicate_id_rows=n-invalid-len(genes),duplicate_ids_same_values=same,duplicate_ids_conflicting_values=conflict,duplicate_ids_conflicting_normalized=norm_conflict,duplicate_id_examples=sorted(examples),unique_valid_normalized_ids=len(good),id_namespace=dict(C.Counter(literal_namespace(g) for g in genes)),numeric_values={k:dict(v) for k,v in vals.items()},raw_count_integrality=dict(raw_int),literal_id_sha256=hash_ids(genes),unique_valid_normalized_sha256=hash_ids(good))
    return meta,genes,good


def target_object(r,old,new,headers,prior,idx,run,fetch=curl):
    # ONLY the exact failing object gets a larger decompression budget.
    if r['key']!=TARGET: raise ValueError('oversize exception not authorized for '+r['key'])
    cache=old if (old/r['key']).is_file() else new; path=cache/r['key']; cached=path.is_file()
    b=path.read_bytes() if cached else fetch(r); digest=check_bytes(b,r,prior)
    cols=headers[r['type']]; groups={}; n=raw=0; pp=[]
    # Spool raw lines per analysis profile, never retain whole decompressed object.
    with tempfile.TemporaryDirectory(prefix='.target_spool_',dir=run) as td:
        handles={}
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(b)) as f:
                while True:
                    line=f.readline(TARGET_LINE_MAX+1)
                    if not line: break
                    raw+=len(line); n+=1
                    if len(line)>TARGET_LINE_MAX or raw>TARGET_RAW_MAX: raise ValueError('target streaming safety budget exceeded')
                    fields=line.decode('utf-8',errors='strict').rstrip('\r\n').split('\t')
                    if len(fields)!=len(cols): raise ValueError('target field count mismatch line '+str(n))
                    row=dict(zip(cols,fields))
                    if row['icgc_donor_id']!=r['donor'] or row['project_code']!=r['project']: raise ValueError('target row donor/project mismatch')
                    k=tuple(row.get(x,'') for x in GROUP_KEYS)
                    if k not in groups:
                        if len(groups)>=TARGET_GROUP_MAX: raise ValueError('target profile count safety budget exceeded')
                        p=P.Path(td)/('profile_%04d.tsv'%len(groups)); groups[k]=p
                    if k not in handles:
                        if len(handles)>=16: handles.pop(next(iter(handles))).close()
                        handles[k]=groups[k].open('ab')
                    handles[k].write(line)
        finally:
            for handle in handles.values(): handle.close()
        if not n: raise ValueError('empty target object')
        for k,p in sorted(groups.items()):
            with p.open('r',encoding='utf-8',newline='') as f:
                rr=(dict(zip(cols,line.rstrip('\r\n').split('\t'))) for line in f)
                pp.append(stream_profile(rr,idx,r['project'],r['type'],r['donor']))
        if sum(m['rows'] for m,_,_ in pp)!=n: raise ValueError('target row reconciliation failed')
    # Install only after full gzip CRC, identity, schema and profile validation.
    if not cached:
        path.parent.mkdir(parents=True,exist_ok=True); fd,tmp=tempfile.mkstemp(prefix='.part_',dir=path.parent)
        try:
            with os.fdopen(fd,'wb') as f: f.write(b)
            try: os.link(tmp,path)
            except FileExistsError:
                if check_bytes(path.read_bytes(),r,prior)!=digest: raise ValueError('target concurrent cache SHA mismatch')
        finally: os.unlink(tmp)
    ch=dict(key=r['key'],project=r['project'],donor=r['donor'],type=r['type'],size=len(b),sha256=digest,etag=r['etag'],rows=n,cached=cached,status='PASS')
    diag={'key':r['key'],'compressed_bytes':len(b),'uncompressed_bytes':raw,'rows':n,'profiles':len(pp),'sha256':digest,'etag':r['etag'],'raw_limit_bytes':TARGET_RAW_MAX,'method':'streamed gzip; partition by original group keys; exact r01 statistic semantics','cached':cached}
    return ch,pp,diag


def execute(args):
    headers,prior,clin_manifest,expr=frozen_inputs(args.inventory,args.clinical)
    prior_rows=verify_failed(args.failed,clin_manifest,expr,prior)
    root=args.output.expanduser(); root.mkdir(parents=True,exist_ok=True); run=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=root)); new=root/('CACHE_'+PARENT_SHA[:16]); new.mkdir(exist_ok=True); old=args.old_cache.expanduser()
    shutil.copyfile(__file__,run/'SCRIPT.py')
    summary={'status':'HOLD_INCOMPLETE','endpoint_mapping':'HOLD','feature_mapping':'HOLD','no_modeling':True,'raw_expression_excluded_from_review':True,'requested_clinical':len(clin_manifest),'requested_expression':len(expr),'candidate_projects':list(CANDIDATES),'inventory_sha256':PARENT_SHA,'clinical_review_sha256':CLINICAL_SHA,'r01_hold_review_sha256':FAILED_SHA,'r01_verified_objects':len(prior_rows),'repair_target':TARGET}
    dump(run/'CONFIG.json',{**summary,'script_sha256':sha(P.Path(__file__).read_bytes()),'workers':args.workers,'old_cache':str(old),'new_cache':str(new),'scope':'all expression objects of three candidate cohorts; all seven clinical crosswalks; US expression not independently re-acquired','feature_rule':'literal ID; no mapping, no collapse; unique finite normalized rows only (RNA nonnegative); counts only, no model','primary_label_rule':'descriptive primary-solid/other label only; not an eligibility rule; no selection among samples','time_rule':'legacy specimen_interval reference origin unresolved; no delayed entry or final endpoint decision','prior_archive_provenance':'three exact SHA256 verified','repair_target_raw_limit':TARGET_RAW_MAX,'standard_raw_limit':MAX_RAW,'repair_rule':'target only; no scientific policy change; reverify all r01 SHA256 and row counts'})
    print('RUN_DIR:',run,flush=True); print('EXPRESSION:',len(expr),'objects;',sum(r['size'] for r in expr),'bytes',flush=True)
    checks=[]; errors=[]; clin=C.defaultdict(list); ms=[]; counts={}
    try:
        missing_bytes=sum(r['size'] for r in clin_manifest+expr if not (old/r['key']).is_file() and not (new/r['key']).is_file())
        summary['estimated_new_compressed_bytes']=missing_bytes
        if shutil.disk_usage(root).free<missing_bytes+TARGET_RAW_MAX+64*1024*1024: raise ValueError('insufficient disk space for missing objects plus audit outputs')
        # Clinical metadata are already present in old cache on normal runs.
        with F.ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs={pool.submit(get_object,r,old,new,headers,prior):r for r in clin_manifest}
            for i,job in enumerate(F.as_completed(jobs),1):
                r=jobs[job]
                try: rr,ch=job.result(); clin[r['type']].extend(rr); checks.append(ch)
                except Exception as e: errors.append({'key':r['key'],'error':repr(e)})
                if i%1000==0 or i==len(jobs): print('CLINICAL',i,'/',len(jobs),'ERROR',len(errors),flush=True)
        if errors: raise ValueError('clinical acquisition incomplete')
        if {t:len(clin[t]) for t in CLIN}!={'donor':1695,'sample':19878,'specimen':4289}: raise ValueError('clinical row count mismatch')
        idx=make_index(clin); grouped=C.defaultdict(list)
        for r in expr: grouped[r['project'],r['type'],r['donor']].append(r)
        def process(k,parts):
            rr=[]; cc=[]
            for r in sorted(parts,key=lambda x:x['key']):
                a,b=get_object(r,old,new,headers,prior); rr.extend(a); cc.append(b)
            return cc,profiles(rr,idx,*k)
        # Bounded batches avoid keeping every large expression profile in RAM.
        target_group=('PACA-CA','exp_seq','DO230463')
        target_parts=grouped.pop(target_group)
        if len(target_parts)!=1 or target_parts[0]['key']!=TARGET: raise ValueError('repair target group mismatch')
        items=sorted(grouped.items())
        ch,pp,diag=target_object(target_parts[0],old,new,headers,prior,idx,run)
        dump(run/'REPAIR_TARGET.json',diag); checks.append(ch)
        print('REPAIR_TARGET_PASS:',diag,flush=True)
        for m,genes,good in pp:
            ms.append(m)
            for subset in ['all']+(['primary_label'] if m['crosswalk_ok'] and m['primary_label'] else []):
                kk=(stratum(m),subset)
                if kk not in counts: counts[kk]=FeatureCounts()
                counts[kk].add(genes,good)
        del pp, m, genes, good
        with F.ThreadPoolExecutor(max_workers=args.workers) as pool:
            done=0
            for start in range(0,len(items),args.workers):
                jobs={pool.submit(process,k,v):k for k,v in items[start:start+args.workers]}
                for job in F.as_completed(jobs):
                    k=jobs[job]
                    try:
                        cc,pp=job.result(); checks.extend(cc)
                        for m,genes,good in pp:
                            ms.append(m); subsets=['all']+(['primary_label'] if m['crosswalk_ok'] and m['primary_label'] else [])
                            for subset in subsets:
                                kk=(stratum(m),subset)
                                if kk not in counts: counts[kk]=FeatureCounts()
                                counts[kk].add(genes,good)
                    except Exception as e: errors.append({'key':'/'.join(k),'error':repr(e)})
                    done+=1
                    if done%50==0 or done==len(items): print('EXPRESSION_GROUPS',done,'/',len(items),'ERROR',len(errors),flush=True)
        if errors or len(checks)!=len(clin_manifest)+len(expr): raise ValueError('expression audit incomplete; no complete aggregates emitted')
        if any(c['key'] in prior_rows and c['rows']!=prior_rows[c['key']] for c in checks): raise ValueError('r01 row count replay mismatch')
        summary['r01_rows_and_sha256_reverified']=len(prior_rows)
        # Local pseudonymous group records, not in review archive. No expression values.
        ms.sort(key=lambda m:(m['project'],m['type'],m['donor'],m['sample_id'],m['analysis_id'],m['assembly'],m['normalization'])); dump(run/'LOCAL_GROUP_PROFILES.json',ms)
        dump(run/'COHORT_AUDIT.json',{p:{t:aggregate([m for m in ms if m['project']==p and (m['type']==t or t=='either_expression')]) for t in EXPR+('either_expression',)} for p in CANDIDATES})
        dump(run/'PLATFORM_AUDIT.json',[dict(stratum=list(k),**aggregate([m for m in ms if stratum(m)==k])) for k in sorted({stratum(m) for m in ms})])
        pair=paired(ms); dump(run/'LOCAL_PAIRED_DONORS.json',pair)
        dump(run/'PAIRED_AUDIT.json',{'project':'PACA-AU','donors_with_both_verified_modalities':len(pair),'donors_shared_sample':sum(r['shared_samples']>0 for r in pair),'donors_shared_specimen':sum(r['shared_specimens']>0 for r in pair),'donors_shared_primary_sample':sum(r['shared_primary_samples']>0 for r in pair),'donors_multiple_shared_primary_samples':sum(r['shared_primary_samples']>1 for r in pair),'shared_primary_endpoint_flags':dict(C.Counter(r['endpoint_flag'] for r in pair if r['shared_primary_samples']>0)),'warning':'same annotated sample ID does not prove aliquot identity or identical preanalytics; no feature harmonization'})
        write_feature_catalog(run,counts)
        unmatched=sum(not m['crosswalk_ok'] for m in ms); summary.update({'expression_groups':len(ms),'expression_donors':len({(m['project'],m['donor']) for m in ms}),'expression_groups_unmatched':unmatched,'paired_donors':len(pair),'status':STATUS_PASS if not unmatched and len({(m['project'],m['donor']) for m in ms})==610 else 'HOLD_CROSSWALK_OR_DONOR_COUNT'})
    except Exception as e: errors.append({'key':'RUN','error':repr(e)}); summary['status']='HOLD_INCOMPLETE_OR_VALIDATION'
    finally:
        summary.update({'verified_objects':len(checks),'verified_clinical':sum(c['type'] in CLIN for c in checks),'verified_expression':sum(c['type'] in EXPR for c in checks),'errors':len(errors)})
        tsv(run/'FILE_CHECKS.tsv',sorted(checks,key=lambda c:c['key']),['key','project','donor','type','size','sha256','etag','rows','cached','status']); tsv(run/'ERRORS.tsv',errors,['key','error']); dump(run/'SUMMARY.json',summary); make_review(run); print('STATUS:',summary['status'],flush=True)
    return 0 if summary['status']==STATUS_PASS else 2


def selftest(args):
    import unittest
    class T(unittest.TestCase):
        def test_real_parents(self):
            h,p,c,e=frozen_inputs(args.inventory,args.clinical); self.assertEqual(len(c),5085); self.assertEqual(len(e),1237); self.assertEqual(len({(r['project'],r['donor']) for r in e}),610); self.assertEqual(sum(r['size'] for r in e),404758471)
        def test_failed_parent(self):
            _,p,c,e=frozen_inputs(args.inventory,args.clinical); rows=verify_failed(args.failed,c,e,p); self.assertEqual(len(rows),6321); self.assertNotIn(TARGET,rows); self.assertTrue(set(rows).issubset(p))
        def test_stream_target_equivalence(self):
            _,h,_=read_parent(args.inventory)
            base={'project_code':'PACA-CA','icgc_donor_id':'DO230463','icgc_sample_id':'SA1','icgc_specimen_id':'SP1','submitted_donor_id':'D1','submitted_sample_id':'S1','submitted_specimen_id':'P1','specimen_type':'Primary tumour - solid tissue','tumour_confirmed':'yes','donor_vital_status':'deceased','donor_survival_time':'100','analysis_id':'A','gene_model':'Ensembl','platform':'HiSeq','assembly_version':'GRCh37','normalized_read_count':'1','raw_read_count':'2'}
            def row(t,**kw): return {k:kw.get(k,base.get(k,'')) for k in h[t]}
            idx=make_index({t:[row(t)] for t in CLIN}); rr=[row('exp_seq',gene_id='ENSG1'),row('exp_seq',gene_id='ENSG1',normalized_read_count='2'),row('exp_seq',gene_id='ENSG2'),row('exp_seq',gene_id='ENSG3',normalized_read_count='-1',raw_read_count='1.5'),row('exp_seq',gene_id='ENSG4',normalized_read_count='inf'),row('exp_seq',gene_id='ENSG5'),row('exp_seq',gene_id='ENSG5',normalized_read_count='1.0'),row('exp_seq',gene_id='ENSG5',raw_read_count='3'),row('exp_seq',gene_id='',normalized_read_count='NA'),row('exp_seq',gene_id='ENSG6',submitted_sample_id='WRONG'),row('exp_seq',gene_id='ENSG1',analysis_id='B')]
            raw=''.join('\t'.join(r[k] for k in h['exp_seq'])+'\n' for r in rr).encode(); b=gzip.compress(raw); r=dict(key=TARGET,project='PACA-CA',donor='DO230463',type='exp_seq',size=len(b),etag=md5(b))
            expected=profiles(rr,idx,'PACA-CA','exp_seq','DO230463')
            with tempfile.TemporaryDirectory() as td:
                p=P.Path(td); old=p/'old'; new=p/'new'; prior={}
                ch,pp,diag=target_object(r,old,new,h,prior,idx,p,fetch=lambda _:b); self.assertEqual(pp,expected); self.assertEqual(ch['rows'],len(rr)); self.assertEqual(diag['uncompressed_bytes'],len(raw)); self.assertEqual((new/TARGET).read_bytes(),b); self.assertFalse(list(p.glob('.target_spool_*')))
                ch2,pp2,_=target_object(r,old,new,h,prior,idx,p,fetch=lambda _:self.fail('network')); self.assertTrue(ch2['cached']); self.assertEqual(pp2,expected)
        def test_target_rejects_corrupt_and_wrong_schema(self):
            _,h,_=read_parent(args.inventory)
            with tempfile.TemporaryDirectory() as td:
                p=P.Path(td); old=p/'old'; new=p/'new'
                b=gzip.compress(b'bad row\n'); r=dict(key=TARGET,project='PACA-CA',donor='DO230463',type='exp_seq',size=len(b),etag=md5(b))
                with self.assertRaisesRegex(ValueError,'field count'): target_object(r,old,new,h,{},None,p,fetch=lambda _:b)
                with self.assertRaisesRegex(ValueError,'size/ETag'): target_object(r,old,new,h,{},None,p,fetch=lambda _:b+b'x')
                with self.assertRaisesRegex(ValueError,'not authorized'): target_object(dict(r,key='other'),old,new,h,{},None,p,fetch=lambda _:b)
                self.assertFalse((new/TARGET).exists()); self.assertFalse(list(p.glob('.target_spool_*')))
        def test_endpoint(self):
            d={'donor_vital_status':'deceased','donor_survival_time':'20','donor_interval_of_last_followup':'25'}; self.assertEqual(endpoint(d),'death_positive_followup_after_death'); d['donor_interval_of_last_followup']='10'; self.assertEqual(endpoint(d),'death_positive'); d['donor_vital_status']='alive'; self.assertEqual(endpoint(d),'alive_positive_conflicting_times'); d['donor_survival_time']=''; self.assertEqual(endpoint(d),'alive_positive')
        def test_duplicate_and_values(self):
            _,h,_=read_parent(args.inventory)
            base={'project_code':'PACA-AU','icgc_donor_id':'DO1','icgc_sample_id':'SA1','icgc_specimen_id':'SP1','submitted_donor_id':'D1','submitted_sample_id':'S1','submitted_specimen_id':'P1','specimen_type':'Primary tumour - solid tissue','tumour_confirmed':'yes','donor_vital_status':'deceased','donor_survival_time':'100','analysis_id':'A','gene_model':'Ensembl','platform':'HiSeq','assembly_version':'GRCh37','normalized_read_count':'1','raw_read_count':'2'}
            def row(t,**kw): return {k:kw.get(k,base.get(k,'')) for k in h[t]}
            idx=make_index({t:[row(t)] for t in CLIN}); rr=[row('exp_seq',gene_id='ENSG1'),row('exp_seq',gene_id='ENSG1',normalized_read_count='2'),row('exp_seq',gene_id='ENSG2'),row('exp_seq',gene_id='ENSG3',raw_read_count='1.5',normalized_read_count='-1'),row('exp_seq',gene_id='ENSG4',normalized_read_count='inf'),row('exp_seq',gene_id='ENSG5'),row('exp_seq',gene_id='ENSG5',normalized_read_count='1.0')]; m,ids,good=profiles(rr,idx,'PACA-AU','exp_seq','DO1')[0]; self.assertEqual(good,{'ENSG2'}); self.assertEqual(m['duplicate_ids_conflicting_normalized'],1); self.assertEqual(m['duplicate_ids_same_values'],1); self.assertEqual(m['raw_count_integrality']['fractional'],1); self.assertTrue(m['crosswalk_ok']); self.assertEqual(m['literal_ids'],5)
        def test_crosswalk_rejects(self):
            _,h,_=read_parent(args.inventory); base={'project_code':'PACA-AU','icgc_donor_id':'DO1','icgc_sample_id':'SA1','icgc_specimen_id':'SP1','submitted_donor_id':'D1','submitted_sample_id':'S1','submitted_specimen_id':'P1'}; c={t:[{k:base.get(k,'') for k in h[t]}] for t in CLIN}; c['sample'][0]['submitted_specimen_id']='OTHER'; self.assertRaises(ValueError,make_index,c)
        def test_features(self):
            a=FeatureCounts(); a.add({'x','y'},{'x'}); a.add({'x','z'},{'x','z'}); self.assertEqual(a.summary()['literal_intersection'],1); self.assertEqual(a.summary()['unique_valid_normalized_intersection'],1); self.assertEqual(a.summary()['literal_union'],3)
            with tempfile.TemporaryDirectory() as td:
                p=P.Path(td); write_feature_catalog(p,{(('PACA-AU','exp_seq','P','G','N','A'),'primary_label'):a}); self.assertEqual(len(gzip.decompress((p/'FEATURE_CATALOG.tsv.gz').read_bytes()).decode().splitlines()),4)
        def test_pairing(self):
            a={'project':'PACA-AU','donor':'DO1','sample_id':'SA1','specimen_id':'SP1','type':'exp_array','crosswalk_ok':True,'primary_label':True,'endpoint_flag':'death_positive'}; b=dict(a,type='exp_seq'); self.assertEqual(paired([a,b])[0]['shared_primary_samples'],1); self.assertEqual(paired([a,dict(b,sample_id='SA2')])[0]['shared_samples'],0); self.assertEqual(paired([a,dict(b,sample_id='SA2')])[0]['shared_specimens'],1)
        def test_cache_preservation(self):
            b=gzip.compress(b'DO1\tPACA-AU\n'); r={'key':'release_28/data/PACA-AU/DO1/donor/part-00000.gz','donor':'DO1','project':'PACA-AU','type':'donor','size':len(b),'etag':md5(b)}; h={'donor':['icgc_donor_id','project_code']}
            with tempfile.TemporaryDirectory() as td:
                old=P.Path(td)/'old'; new=P.Path(td)/'new'; p=old/r['key']; p.parent.mkdir(parents=True); p.write_bytes(b); rr,ch=get_object(r,old,new,h,{r['key']:sha(b)},fetch=lambda _:self.fail('network')); self.assertTrue(ch['cached']); self.assertFalse((new/r['key']).exists()); self.assertEqual(p.read_bytes(),b)
        def test_review_privacy(self):
            with tempfile.TemporaryDirectory() as td:
                p=P.Path(td); (p/'SUMMARY.json').write_text('{}'); (p/'LOCAL_GROUP_PROFILES.json').write_text('private'); (p/'LOCAL_PAIRED_DONORS.json').write_text('private'); z=make_review(p)
                with zipfile.ZipFile(z) as f: self.assertEqual(f.namelist(),['SUMMARY.json'])
    return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(T)).wasSuccessful() else 1


def locate(name,root):
    home=P.Path.home(); a=home/'Downloads'/name
    if a.is_file(): return a
    base=home/root; matches=sorted(base.glob('*/'+name)) if base.is_dir() else []
    return matches[0] if len(matches)==1 else a

if __name__=='__main__':
    ap=argparse.ArgumentParser(description='Full expression/clinical QC, no endpoint or feature mapping lock, no modeling'); ap.add_argument('--inventory',type=P.Path,default=locate(PARENT,'P6_ICGC_R28_FULL_INVENTORY_RUNS')); ap.add_argument('--clinical',type=P.Path,default=locate(CLINICAL,'P6_ICGC_R28_CLINICAL_CROSSWALK_RUNS')); ap.add_argument('--failed',type=P.Path,default=locate(FAILED,'P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS')); ap.add_argument('--old-cache',type=P.Path,default=P.Path.home()/'P6_ICGC_R28_CLINICAL_CROSSWALK_RUNS'/('CACHE_'+PARENT_SHA[:16])); ap.add_argument('--output',type=P.Path,default=P.Path.home()/'P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS'); ap.add_argument('--workers',type=int,default=2,choices=range(1,5)); ap.add_argument('--self-test',action='store_true'); a=ap.parse_args(); sys.exit(selftest(a) if a.self_test else execute(a))
