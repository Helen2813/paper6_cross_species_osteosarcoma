#!/usr/bin/env python3
"""ICGC R28 lineage / clinical source evidence / GPL10558 annotation audit.
No outcomes used for optimization; no final eligibility or feature lock; no modeling.
Review ZIP contains aggregate counts only. Public annotation download only; no EGA access.
"""
import argparse, collections as C, csv, datetime as dt, gzip, hashlib, io, json, pathlib as P, re, sys, tempfile, unittest, urllib.request, zipfile
PREFIX='P6_ICGC_R28_LINEAGE_ANNOTATION_GATE'
PROV='P6_ICGC_R28_ENDPOINT_PROVENANCE_GATE_20261213T152954Z_0hi0me4f_review.zip'
PROV_SHA='a6fc03984e3f6984a4e580fd78aad87da186f088280e96a25222bd3b7de0490f'
R02='P6_ICGC_R28_FULL_EXPRESSION_QC_R02_REPAIR_20261213T150755Z_gpcyp0iy_review.zip'
R02_SHA='5cacc0d4535c4f05991a4541c4a5fc64d85951ce3e7d73fe27fa2eab598c14fd'
INV='P6_ICGC_R28_FULL_INVENTORY_SCHEMA_20261213T042703Z_04ze0xss_review.zip'
INV_SHA='95a68d5a663f46ccc6e951c8b85f9ab63859fc6e77bd1ea07748fd4fb44c350e'
V062='P6_V062_PANCREAS_ENDPOINT_FEASIBILITY_20261209T195901Z_a4ae5115_review.zip'
V062_SHA='ebbd8b3404994166a5583aca7921ce0f82b84d369f0952bdc6a510dee4e7b335'
GPL_URL='https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL10nnn/GPL10558/soft/GPL10558_family.soft.gz'
EXPECTED={('PACA-AU','exp_array'):269,('PACA-AU','exp_seq'):92,('PACA-CA','exp_seq'):264,('OV-AU','exp_seq'):111}
STUDIES=('ICGCMICRO','ICGCSEQ','PCSI')
ID_FIELDS=('donor','sample','specimen','submitted_donor','submitted_sample')
STUDY_FIELDS={'study','studyid','studyname','dataset','datasetid','datasetname','cohort','cohortid','cohortname','studylabel'}
SAMPLE_FIELDS={'sample','sampleid','samplename','sampleaccession','sampleidentifier','sampleids','samplekey','sampletitle','geoaccession','gsm','patient','patientid','patientidentifier','donor','donorid','subjectid','submittedsampleid','submitteddonorid','icgcsampleid','icgcdonorid','specimenid','id','rownames','rowname','colname','colnames','barcode','samplebarcode','patientbarcode','samplecolumn'}
MISSING={'','na','n/a','null','none','unknown','not available','not applicable','not reported','-','[not available]','[not applicable]','[not reported]'}
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8')
def tsv(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8')),delimiter='\t'))
def norm_header(s):return re.sub(r'[^a-z0-9]','',s.lower())
def study_name(x):
    n=re.sub(r'[^A-Z0-9]','',x.upper());return next((k for k in STUDIES if n in (k,k+'SUMEXP',k+'ESET')),None)
def study_path(p):
    return next((k for k in STUDIES if re.search(r'(?<![A-Za-z0-9])'+k+r'(?![A-Za-z0-9])',p,re.I)),None)
def locate(name,root):
    home=P.Path.home(); opts=sorted((home/root).glob('*/'+name))+[home/'Downloads'/name];return next((p for p in opts if p.is_file()),opts[-1])
def check_zip(p,expected):
    if sha(p.read_bytes())!=expected:raise ValueError('parent SHA256 mismatch: '+p.name)
    with zipfile.ZipFile(p) as z:
        if z.testzip() or len(z.namelist())!=len(set(z.namelist())):raise ValueError('invalid ZIP: '+p.name)
def agg(rr):
    by={}
    for r in rr:
        if r['donor'] in by and by[r['donor']]!=r['endpoint_flag']:raise ValueError('inconsistent endpoint across profiles')
        by[r['donor']]=r['endpoint_flag']
    return {'groups':len(rr),'donors':len(by),'endpoint_flags':dict(C.Counter(by.values())),'timing_groups':dict(C.Counter(r['specimen_interval_kind'] for r in rr)),'hypothetical_timing_groups':dict(C.Counter(r['hypothetical_timing'] for r in rr))}
def profile_check(rr,z):
    if len(rr)!=736 or C.Counter((r['project'],r['type']) for r in rr)!=EXPECTED or len({(r['project'],r['donor']) for r in rr})!=610:raise ValueError('profile counts mismatch')
    fields=('project','type','donor','sample','specimen','analysis','platform','normalization','assembly','gene_model')
    if len({tuple(r[k] for k in fields) for r in rr})!=len(rr) or sum(r['rows'] for r in rr)!=39793466:raise ValueError('profile groups or rows mismatch')
    for a in json.loads(z.read('SUBGROUP_EVIDENCE.json')):
        v=[r for r in rr if r['project']==a['project'] and (a['type']=='either_expression' or r['type']==a['type'])]
        sub=a['subset']
        if sub=='primary_label':v=[r for r in v if r['primary_label']]
        elif sub=='primary_solid':v=[r for r in v if r['specimen_type']=='Primary tumour - solid tissue']
        elif sub=='primary_other':v=[r for r in v if r['specimen_type']=='Primary tumour - other']
        elif sub=='literal_histology':v=[r for r in v if r['specimen_type']==a['specimen_type'] and r['histology']==a['histology']]
        elif sub!='all':raise ValueError('unknown subgroup')
        if any(a[k]!=x for k,x in agg(v).items()):raise ValueError('profile aggregate mismatch')
    by=C.defaultdict(lambda:C.defaultdict(list))
    for r in rr:
        if r['project']=='PACA-AU':by[r['donor']][r['type']].append(r)
    pairs=[];both=0
    for d,m in by.items():
        if not m['exp_array'] or not m['exp_seq']:continue
        both+=1;common={(a['sample'],a['specimen']) for a in m['exp_array'] for b in m['exp_seq'] if a['primary_label'] and b['primary_label'] and (a['sample'],a['specimen'])==(b['sample'],b['specimen'])}
        if common:
            ar=[r for r in m['exp_array'] if (r['sample'],r['specimen']) in common];pairs.append((d,' | '.join(sorted({r['histology'] for r in ar})),ar[0]['endpoint_flag'],' | '.join(sorted({r['specimen_interval_kind'] for r in ar}))))
    p=json.loads(z.read('PAIR_EVIDENCE.json'))
    if both!=p['donors_both'] or len(pairs)!=p['shared_primary'] or any(dict(C.Counter(x[i] for x in pairs))!=p[k] for i,k in [(1,'histology_combinations'),(2,'endpoint_flags'),(3,'timing_combinations')]):raise ValueError('pair evidence mismatch')
    src=[]
    for (p,t),n in EXPECTED.items():
        v=[r for r in rr if (r['project'],r['type'])==(p,t)];acc={x for r in v for x in r['metadata']['raw_data_accession'] if x.strip()}; src.append({'project':p,'type':t,'profiles':n,'unique_accessions':len(acc),'public_study_accessions':sorted(x for x in acc if re.fullmatch(r'(?:GSE|GPL|EGAS|EGAD)\d+',x)),'accession_prefixes':dict(C.Counter(re.match(r'[A-Za-z]+',x).group(0) if re.match(r'[A-Za-z]+',x) else 'other' for x in acc))})
    parent={(r['project'],r['type']):r for r in json.loads(z.read('SOURCE_EVIDENCE.json'))}
    for s in src:
        q=parent[s['project'],s['type']]
        if s['unique_accessions']!=q['accession_nonempty_distinct'] or s['accession_prefixes']!=q['accession_prefixes']:raise ValueError('source summary mismatch')
    return src,pairs

def probe_ids(z):
    a=set()
    with z.open('FEATURE_CATALOG.tsv.gz') as f,gzip.GzipFile(fileobj=f) as g,io.TextIOWrapper(g,encoding='utf-8') as t:
        for r in csv.DictReader(t,delimiter='\t'):
            if r['stratum_id']=='S003' and r['groups_unique_valid_normalized']==r['groups_total']:
                x=r['literal_feature_id']
                if x in a or not re.fullmatch(r'ILMN_\d+',x):raise ValueError('unexpected probe ID')
                a.add(x)
    if len(a)!=47265:raise ValueError('probe count mismatch')
    return a

def parse_gpl(path,probes,local_map):
    seen={}; header=None; platform=False; ended=False; total=0
    op=gzip.open if path.name.endswith('.gz') else open
    with op(path,'rt',encoding='utf-8',errors='strict',newline='') as f:
        for line in f:
            line=line.rstrip('\r\n')
            if line=='^PLATFORM = GPL10558':platform=True
            if line=='!platform_table_begin':
                if header is not None:raise ValueError('multiple platform tables')
                header=next(f).rstrip('\r\n').split('\t'); required={'ID','Entrez_Gene_ID','RefSeq_ID','Symbol','SEQUENCE'}
                if not required<=set(header) or len(set(header))!=len(header):raise ValueError('unexpected GPL header')
                break
        if not platform or header is None:raise ValueError('not GPL10558 platform SOFT')
        for line in f:
            line=line.rstrip('\r\n')
            if line=='!platform_table_end':ended=True;break
            parts=line.split('\t')
            if len(parts)!=len(header):raise ValueError('GPL table row width mismatch')
            r=dict(zip(header,parts)); key=r['ID']; total+=1
            if key in probes:
                if key in seen:raise ValueError('duplicate probe in annotation')
                seen[key]=r
    if not ended or not total:raise ValueError('incomplete GPL table')
    counts=C.Counter();genes=C.Counter()
    with local_map.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['probe_id','entrez_literal','refseq_literal','symbol_literal','sequence','status'])
        for key in sorted(probes):
            r=seen.get(key)
            if r is None:counts['probe_absent']+=1;w.writerow([key,'','','','','probe_absent']);continue
            e=r['Entrez_Gene_ID'].strip();status='single_numeric_entrez' if re.fullmatch(r'[1-9]\d*',e) else ('missing_entrez' if e.lower() in MISSING or e in ('0','---') else 'non_single_or_other_entrez')
            counts[status]+=1
            if status=='single_numeric_entrez':genes[e]+=1
            w.writerow([key,e,r['RefSeq_ID'],r['Symbol'],r['SEQUENCE'],status])
    return {'platform_rows':total,'input_probes':len(probes),'exact_probe_matches':len(seen),'status_counts':dict(counts),'distinct_single_numeric_entrez':len(genes),'genes_with_multiple_probes':sum(n>1 for n in genes.values()),'maximum_probes_per_gene':max(genes.values(),default=0),'source_sha256':sha(path.read_bytes()),'warning':'literal platform annotation only, no current Entrez validation, Ensembl orthology or probe collapse'}

def fetch_gpl(dest):
    # Bounded public annotation download; no credentials or patient IDs sent.
    req=urllib.request.Request(GPL_URL,headers={'User-Agent':'P6-source-audit/1.0'})
    temp=dest.with_suffix('.part'); total=0
    try:
        with urllib.request.urlopen(req,timeout=90) as r,temp.open('xb') as f:
            if not r.geturl().startswith('https://ftp.ncbi.nlm.nih.gov/'):raise ValueError('unexpected annotation redirect')
            while True:
                b=r.read(1024*1024)
                if not b:break
                total+=len(b)
                if total>100*1024*1024:raise ValueError('annotation download cap exceeded')
                f.write(b)
        temp.rename(dest)
    finally:
        if temp.exists():temp.unlink()

def audit_table(b,label,rr):
    try:
        text=b.decode('utf-8-sig'); sep=',' if re.sub(r'\.gz$','',label.lower()).endswith('.csv') else '\t'; reader=csv.DictReader(io.StringIO(text),delimiter=sep)
        if not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames):return {'table':label,'status':'UNSUPPORTED_HEADER'}
        fields=reader.fieldnames; sf=[x for x in fields if norm_header(x) in STUDY_FIELDS]; ids=[x for x in fields if norm_header(x) in SAMPLE_FIELDS or x=='']; from_path=study_path(label)
        if not ids or (not sf and not from_path):return {'table':label,'status':'NO_RECOGNIZED_STUDY_ID_SCHEMA','columns':fields[:100]}
        groups=C.defaultdict(list);total=0;ambig=0
        for r in reader:
            total+=1
            names={study_name(r.get(x) or '') for x in sf}-{None}
            if len(names)>1 or (names and from_path and from_path not in names):ambig+=1;continue
            k=next(iter(names),from_path)
            if k:groups[k].append(r)
        out=[]
        for k,rows in sorted(groups.items()):
            for field in ids:
                vals={r[field].strip() for r in rows if r.get(field) and r[field].strip().lower() not in MISSING};
                if not vals:continue
                for (p,t) in EXPECTED:
                    v=[r for r in rr if (r['project'],r['type'])==(p,t)]
                    for f in ID_FIELDS:
                        matched=[r for r in v if r[f] in vals];out.append({'study':k,'metadata_field':field,'metadata_rows':len(rows),'distinct_literal_ids':len(vals),'project':p,'type':t,'icgc_field':f,'matched_distinct_ids':len({r[f] for r in matched}),'matched_donors':len({r['donor'] for r in matched}),'matched_profiles':len(matched)})
        return {'table':label,'status':'CANDIDATE_EXACT_MATCH_AUDIT' if out else 'NO_RECOGNIZED_STUDY_ROWS','rows':total,'ambiguous_study_rows':ambig,'study_fields':sf,'id_fields':ids,'results':out}
    except (UnicodeError,csv.Error,ValueError,TypeError) as e:return {'table':label,'status':'HOLD_PARSE','error':type(e).__name__}
def metadata_audit(paths,rr):
    result=[];manifest=[]
    def accept(n):return n.lower().endswith(('.tsv','.csv','.tsv.gz','.csv.gz'))
    def handle(b,label):
        if label.lower().endswith('.gz'):
            with gzip.GzipFile(fileobj=io.BytesIO(b)) as f:b=f.read(20*1024*1024+1)
        if len(b)>20*1024*1024:return {'table':label,'status':'SKIP_SIZE_CAP'}
        return audit_table(b,label,rr)
    for p in paths:
        if not p.is_file():manifest.append({'file':p.name,'status':'MISSING'});continue
        if p.stat().st_size>100*1024*1024:manifest.append({'file':p.name,'status':'SKIP_SIZE_CAP'});continue
        h=sha(p.read_bytes());verified=p.name==V062 and h==V062_SHA
        if p.name==V062 and not verified:raise ValueError('V062 SHA mismatch')
        manifest.append({'file':p.name,'sha256':h,'exact_v062_parent':verified})
        if p.suffix=='.zip':
            with zipfile.ZipFile(p) as z:
                for i in z.infolist():
                    if accept(i.filename) and i.file_size<=20*1024*1024:result.append(handle(z.read(i),p.name+'::'+i.filename))
        elif accept(p.name):result.append(handle(p.read_bytes(),p.name))
    return {'inputs':manifest,'tables':result,'status':'CANDIDATE_MATCH_EVIDENCE' if any(t.get('results') for t in result) else 'HOLD_NO_RECOGNIZED_STUDY_ID_TABLE','warning':'literal equality is candidate linkage, not verified donor identity; zero matches cannot establish independence; no fuzzy matching'}

def clinical_detail(rr,inv,r02,caches):
    with zipfile.ZipFile(inv) as z:
        hdr=gzip.decompress(z.read('raw_headers/release_28/headers/specimen.tsv.gz')).decode().rstrip('\r\n').split('\t')
    with zipfile.ZipFile(r02) as z:checks=tsv(z.read('FILE_CHECKS.tsv'))
    wanted={(r['project'],r['donor']) for r in rr}; idx={}
    for q in checks:
        if q['type']!='specimen' or (q['project'],q['donor']) not in wanted:continue
        f=next((p/q['key'] for p in caches if (p/q['key']).is_file()),None)
        if f is None:raise FileNotFoundError('missing specimen cache')
        b=f.read_bytes()
        if len(b)!=int(q['size']) or sha(b)!=q['sha256'] or hashlib.md5(b).hexdigest()!=q['etag']:raise ValueError('specimen cache hash mismatch')
        lines=gzip.decompress(b).decode().splitlines()
        if len(lines)!=int(q['rows']):raise ValueError('specimen row count mismatch')
        for line in lines:
            v=line.split('\t')
            if len(v)!=len(hdr):raise ValueError('specimen schema')
            d=dict(zip(hdr,v));k=(d['project_code'],d['icgc_specimen_id'])
            if k in idx or (d['project_code'],d['icgc_donor_id'])!=(q['project'],q['donor']):raise ValueError('specimen identity')
            idx[k]=d
    groups=C.defaultdict(list)
    for r in rr:
        d=idx[r['project'],r['specimen']]
        if d['icgc_donor_id']!=r['donor'] or d['specimen_type']!=r['specimen_type'] or d['tumour_histological_type']!=r['histology'] or d['specimen_interval']!=r['specimen_interval']:raise ValueError('specimen evidence mismatch')
        if r['primary_label']:groups[r['project'],r['specimen_type'],r['histology']].append((r,d))
    out=[]
    for (p,st,h),v in sorted(groups.items()):
        # no free-text, biobank IDs, or patient IDs in return archive. Values remain local.
        grades=C.Counter((d['tumour_grading_system']+' | '+d['tumour_grade']) for r,d in v)
        out.append({'project':p,'specimen_type':st,'histology':h,'profiles':len(v),'donors':len({r['donor'] for r,d in v}),'grade_combinations_by_profile':dict(grades),'other_description_nonempty_profiles':sum(bool(d['specimen_type_other'].strip()) for r,d in v),'treatment_label_counts_by_profile':dict(C.Counter(d['specimen_donor_treatment_type'] for r,d in v)),'endpoint_flags':agg([r for r,d in v])['endpoint_flags']})
    return out

def run(a):
    a.output.mkdir(parents=True,exist_ok=True); dest=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output));print('RUN_DIR:',dest,flush=True)
    summary={'status':'HOLD_INCOMPLETE','endpoint_lock':'HOLD','feature_lock':'HOLD','independence_lock':'HOLD','no_modeling':True,'parent_sha256':{'provenance':PROV_SHA,'r02':R02_SHA,'inventory':INV_SHA},'steps':{},'script_sha256':sha(P.Path(__file__).read_bytes())};errors=[]
    def step(name,fn):
        try:
            result=fn();dump(dest/(name+'.json'),result);state=result.get('status','') if isinstance(result,dict) else '';summary['steps'][name]=state if state.startswith('HOLD') else 'PASS_EVIDENCE_ONLY';print(name,summary['steps'][name],flush=True)
        except Exception as e:
            summary['steps'][name]='HOLD';errors.append({'step':name,'error_type':type(e).__name__,'reason':str(e)[:300] if not isinstance(e,KeyError) else 'missing required key'});print(name,'HOLD',type(e).__name__,flush=True)
    try:
        for p,h in [(a.provenance,PROV_SHA),(a.r02,R02_SHA),(a.inventory,INV_SHA)]:check_zip(p,h)
        local=a.profiles or a.provenance.parent/'LOCAL_PROFILE_EVIDENCE.json'
        rr=json.loads(local.read_text());summary['local_profiles_sha256']=sha(local.read_bytes())
        with zipfile.ZipFile(a.provenance) as z:src,pairs=profile_check(rr,z)
        summary['steps']['PARENT_AND_PROFILE_REPLAY']='PASS_AGGREGATES_NOT_BYTE_BINDING';dump(dest/'PUBLIC_SOURCE_ACCESSIONS.json',src)
        step('CLINICAL_GRADE_EVIDENCE',lambda:clinical_detail(rr,a.inventory,a.r02,a.cache))
        v062=a.metagx or locate(V062,'P6_NEW_BENCHMARK_RUNS'); inputs=[v062]+a.metadata
        # Discover only earlier project-specific metadata runs, never scan the whole home folder.
        if not a.metagx:
            root=P.Path.home()/'P6_NEW_BENCHMARK_RUNS'
            for pat in ('P6_V061B_METAGX_METADATA_RECOVERY_FROM_20261209T192427Z_*','P6_V062_PANCREAS_ENDPOINT_FEASIBILITY_20261209T195901Z_a4ae5115'):
                for d in sorted(root.glob(pat)):
                    if d.is_dir():
                        for f in sorted(d.rglob('*')):
                            if f.is_file() and f.stat().st_size<=20*1024*1024 and (f.name.lower().endswith(('.tsv','.csv','.tsv.gz','.csv.gz')) and (study_path(f.name) or re.search(r'metadata|clinical|pheno|sample|coldata|endpoint',f.name,re.I)) or f.name.startswith('P6_V061B_METAGX_METADATA_RECOVERY_') and f.name.endswith('_review.zip')):inputs.append(f)
            # Avoid duplicate input paths, preserve each separate source and report separately.
        inputs=list(dict.fromkeys(inputs))
        step('METAGX_LITERAL_LINKAGE',lambda:metadata_audit(inputs,rr))
        with zipfile.ZipFile(a.r02) as z:probes=probe_ids(z)
        def annotation():
            gpl=a.gpl_soft
            if gpl is None:
                if a.offline:raise FileNotFoundError('offline: supply --gpl-soft')
                gpl=dest/'GPL10558_family.soft.gz';fetch_gpl(gpl)
            return dict(source_url=GPL_URL,**parse_gpl(gpl,probes,dest/'LOCAL_GPL10558_PROBE_MAP.tsv'))
        step('GPL10558_ANNOTATION',annotation)
        summary['status']='PASS_EVIDENCE_HOLD_LOCKS' if not errors and not any(x.startswith('HOLD') for x in summary['steps'].values()) else 'PARTIAL_EVIDENCE_HOLD_LOCKS'
    except Exception as e:errors.append({'step':'PARENT_OR_PROFILE','error_type':type(e).__name__,'reason':str(e)[:300] if not isinstance(e,KeyError) else 'missing required key'});print('HOLD:',type(e).__name__,flush=True)
    summary['errors']=len(errors);dump(dest/'SUMMARY.json',summary);dump(dest/'ERRORS.json',errors);(dest/'SCRIPT.py').write_bytes(P.Path(__file__).read_bytes())
    zipout=dest/(dest.name+'_review.zip')
    with zipfile.ZipFile(zipout,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n in ['SUMMARY.json','ERRORS.json','PUBLIC_SOURCE_ACCESSIONS.json','CLINICAL_GRADE_EVIDENCE.json','METAGX_LITERAL_LINKAGE.json','GPL10558_ANNOTATION.json','SCRIPT.py']:
            if (dest/n).exists():z.write(dest/n,n)
    print('REVIEW_ZIP:',zipout,flush=True);print('STATUS:',summary['status'],flush=True);return 0 if summary['status']=='PASS_EVIDENCE_HOLD_LOCKS' else 2

class Tests(unittest.TestCase):
    def test_study(self):self.assertEqual(study_name('ICGCMICRO_SumExp'),'ICGCMICRO');self.assertIsNone(study_name('notPCSI'));self.assertEqual(study_path('metadata/PCSI.tsv'),'PCSI')
    def test_link(self):
        rr=[dict(project='PACA-AU',type='exp_array',donor='D',sample='S',specimen='SP',submitted_donor='P1',submitted_sample='X')];a=audit_table(b'study\tsample_id\nICGCMICRO\tX\nICGCMICRO\tx\n','a.tsv',rr);hits=[x for x in a['results'] if x['matched_donors']];self.assertEqual(len(hits),1);self.assertEqual(hits[0]['icgc_field'],'submitted_sample');self.assertEqual(hits[0]['matched_distinct_ids'],1)
    def test_no_study(self):self.assertEqual(audit_table(b'sample_id\nX\n','a.tsv',[])['status'],'NO_RECOGNIZED_STUDY_ID_SCHEMA')
    def test_gpl(self):
        with tempfile.TemporaryDirectory() as x:
            p=P.Path(x); f=p/'a.soft';f.write_text('^PLATFORM = GPL10558\n!platform_table_begin\nID\tEntrez_Gene_ID\tRefSeq_ID\tSymbol\tSEQUENCE\nILMN_1\t1\tNM_1\tA\tAC\nILMN_2\t1\tNM_1\tA\tAC\nILMN_3\t2 /// 3\t\t\tAA\n!platform_table_end\n');a=parse_gpl(f,{'ILMN_1','ILMN_2','ILMN_3','ILMN_4'},p/'m.tsv');self.assertEqual(a['exact_probe_matches'],3);self.assertEqual(a['genes_with_multiple_probes'],1);self.assertEqual(a['status_counts']['probe_absent'],1);f.write_text(f.read_text().replace('!platform_table_end',''));self.assertRaises(ValueError,parse_gpl,f,{'ILMN_1'},p/'m.tsv')
    def test_metadata_missing(self):
        with tempfile.TemporaryDirectory() as x:
            a=metadata_audit([P.Path(x)/'missing.tsv'],[]);self.assertEqual(a['status'],'HOLD_NO_RECOGNIZED_STUDY_ID_TABLE')
    def test_metadata_zip(self):
        with tempfile.TemporaryDirectory() as x:
            p=P.Path(x)/'source.zip'
            with zipfile.ZipFile(p,'w') as z:z.writestr('metadata/PCSI.tsv','sample_id\nS\n')
            rr=[dict(project='PACA-CA',type='exp_seq',donor='D',sample='S',specimen='SP',submitted_donor='P1',submitted_sample='X')];a=metadata_audit([p],rr);self.assertEqual(a['status'],'CANDIDATE_MATCH_EVIDENCE');self.assertTrue(any(v['matched_donors']==1 for v in a['tables'][0]['results']))
    def test_aggregate(self):
        q=dict(donor='D',endpoint_flag='alive_positive',specimen_interval_kind='missing',hypothetical_timing='not_comparable');self.assertEqual(agg([q,q])['donors'],1);self.assertRaises(ValueError,agg,[q,dict(q,endpoint_flag='death_positive')])
def main():
    h=P.Path.home();p=argparse.ArgumentParser(description=__doc__);p.add_argument('--provenance',type=P.Path,default=locate(PROV,'P6_ICGC_R28_ENDPOINT_PROVENANCE_RUNS'));p.add_argument('--r02',type=P.Path,default=locate(R02,'P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS'));p.add_argument('--inventory',type=P.Path,default=locate(INV,'P6_ICGC_R28_FULL_INVENTORY_RUNS'));p.add_argument('--profiles',type=P.Path);p.add_argument('--metagx',type=P.Path);p.add_argument('--metadata',type=P.Path,action='append',default=[]);p.add_argument('--gpl-soft',type=P.Path);p.add_argument('--offline',action='store_true');p.add_argument('--cache',type=P.Path,action='append');p.add_argument('--output',type=P.Path,default=h/'P6_ICGC_R28_LINEAGE_ANNOTATION_RUNS');p.add_argument('--self-test',action='store_true');a=p.parse_args();a.cache=a.cache or [h/'P6_ICGC_R28_CLINICAL_CROSSWALK_RUNS'/('CACHE_'+INV_SHA[:16]),h/'P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS'/('CACHE_'+INV_SHA[:16])]
    if a.self_test:
        r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));
        if not r.wasSuccessful():return 2
        if all(x.is_file() for x in [a.provenance,a.r02,a.inventory]):
            for q,s in [(a.provenance,PROV_SHA),(a.r02,R02_SHA),(a.inventory,INV_SHA)]:check_zip(q,s)
            with zipfile.ZipFile(a.r02) as z:print('PARENT_ARCHIVES_AND_PROBES_PASS:',len(probe_ids(z)))
        else:print('PARENT CHECK NOT RUN: exact archives not found')
        return 0
    return run(a)
if __name__=='__main__':sys.exit(main())
