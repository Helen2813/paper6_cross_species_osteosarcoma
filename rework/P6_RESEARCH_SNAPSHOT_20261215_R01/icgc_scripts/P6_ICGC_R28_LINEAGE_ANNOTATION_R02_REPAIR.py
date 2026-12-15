#!/usr/bin/env python3
"""ICGC R28 lineage R02: cached MetaGx identifiers and platform-only GPL10558 audit.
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
    with op(path,'rt',encoding='utf-8-sig',errors='strict',newline='') as f:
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
                seen[key]={k:r[k] for k in ('Entrez_Gene_ID','RefSeq_ID','Symbol','SEQUENCE')}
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

# R02 repair. Retain original literal-linkage, parent and probe parsers.
import shutil, subprocess, urllib.parse, os
PREFIX='P6_ICGC_R28_LINEAGE_ANNOTATION_R02_REPAIR'
R01='P6_ICGC_R28_LINEAGE_ANNOTATION_GATE_20261213T154957Z_jjck1app_review.zip'
R01_SHA='22b86d17db66ba0d42a03455ca70fb0455c38acbc41e1fb645e0d819da81d848'
PROFILE_SHA='b1cd8e03e2041af59907e8e2f4fb6eae296ea4f8bc45a983e2cb91bf3358dc0e'
GPL_URL='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL10558&targ=self&view=full&form=text'
EXPECTED_META={'ICGCMICRO':265,'ICGCSEQ':95,'PCSI':210}
SAMPLE_FIELDS.update({'coldatarownames','samplelabel','patientlabel','originalsampleid','originalpatientid','originalid','patientname','subject','subjectname','sampleaccessionnumber','accession','accessionnumber','caseid','clinicalid','submittedid','biopsyid','tumourid','tumorid'})
# Cached-only, targeted ExperimentHub recovery. Individual identifiers stay local.
R_EXPORT=r'''
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==1L)
out <- args[[1]]
suppressPackageStartupMessages({library(ExperimentHub);library(SummarizedExperiment)})
keys <- c("ICGCMICRO", "ICGCSEQ", "PCSI")
normal <- function(x) toupper(gsub("[^[:alnum:]]", "", sub("[.](rds|rda|RData)([.]gz)?$", "", basename(x), ignore.case=TRUE)))
ident <- function(x) tolower(gsub("[^[:alnum:]]", "", x))
allowed <- c("sample", "sampleid", "samplename", "samplelabel", "sampleaccession", "sampleidentifier", "sampleids", "samplekey", "sampletitle", "geoaccession", "gsm", "patient", "patientid", "patientlabel", "patientidentifier", "donor", "donorid", "subjectid", "subject", "subjectname", "submittedsampleid", "submitteddonorid", "icgcsampleid", "icgcdonorid", "specimenid", "id", "rownames", "rowname", "colname", "colnames", "barcode", "samplebarcode", "patientbarcode", "samplecolumn", "originalsampleid", "originalpatientid", "originalid", "patientname", "sampleaccessionnumber", "accession", "accessionnumber", "caseid", "clinicalid", "submittedid", "biopsyid", "tumourid", "tumorid")
write_tsv <- function(x,p) write.table(x,p,sep="\t",row.names=FALSE,col.names=TRUE,quote=TRUE,na="",fileEncoding="UTF-8")
eh <- ExperimentHub(localHub=TRUE)
hub <- query(eh,"MetaGxPancreas")
titles <- as.character(mcols(hub)$title)
ids <- names(hub)
stopifnot(length(titles)==length(ids))
write_tsv(data.frame(hub_id=ids,title=titles),file.path(out,"HUB_CATALOG_LOCAL.tsv"))
ver <- function(p) if(requireNamespace(p,quietly=TRUE)) as.character(packageVersion(p)) else "not_installed"
manifest <- data.frame(key=c("R_version","MetaGxPancreas_version","ExperimentHub_version","SummarizedExperiment_version","hub_snapshot","cache_only"),value=c(R.version.string,ver("MetaGxPancreas"),ver("ExperimentHub"),ver("SummarizedExperiment"),as.character(snapshotDate(eh)),"TRUE"))
write_tsv(manifest,file.path(out,"R_ENV.tsv"))
status <- list()
for (key in keys) {
  s <- data.frame(study=key,status="HOLD",hub_id="",n_samples=NA_integer_,n_features=NA_integer_,n_id_columns=NA_integer_,title="",stringsAsFactors=FALSE)
  tryCatch({
    hit <- which(normal(titles) %in% c(key,paste0(key,"SUMEXP"),paste0(key,"SUMMARIZEDEXPERIMENT")))
    if(length(hit)!=1L) {s$status <- if(length(hit)==0L) "HOLD_NO_EXACT_HUB_TITLE" else "HOLD_AMBIGUOUS_HUB_TITLE"}
    else {
      s$hub_id <- ids[[hit]];s$title <- titles[[hit]]
      obj <- hub[[s$hub_id]]
      if(!is(obj,"SummarizedExperiment")) stop("not SummarizedExperiment")
      cd <- as.data.frame(colData(obj), stringsAsFactors=FALSE)
      labs <- colnames(obj)
      if(is.null(labs)||length(labs)!=ncol(obj)||nrow(cd)!=ncol(obj)||anyNA(labs)||any(!nzchar(labs))) stop("sample metadata dimensions or labels")
      if(!identical(rownames(cd),labs)) stop("colData labels differ from assay colnames")
      result <- data.frame(study=rep(key,length(labs)),sample_id=labs,rownames=rownames(cd),stringsAsFactors=FALSE,check.names=FALSE)
      keep <- which(ident(names(cd)) %in% allowed)
      for(j in keep) {
        v <- cd[[j]]
        if(is.atomic(v)&&is.null(dim(v))&&length(v)==length(labs)) {
          nm <- names(cd)[[j]]
          # Preserve literal column names when possible; sample_id is reserved for assay labels.
          if(nm %in% names(result)) {
            if(identical(as.character(v),as.character(result[[nm]]))) next
            nm <- paste0("cd_",nm)
          }
          if(nm %in% names(result)) stop("duplicate ID column name")
          result[[nm]] <- as.character(v)
        }
      }
      write_tsv(result,file.path(out,paste0(key,".tsv")))
      s$n_samples <- ncol(obj);s$n_features <- nrow(obj);s$n_id_columns <- ncol(result)-1L;s$status <- "PASS_CACHED_METADATA"
      rm(obj,cd,result);invisible(gc())
    }
  },error=function(e){s$status <<- "HOLD_RESOURCE_OR_SCHEMA";message(key,": ",conditionMessage(e))})
  status[[key]] <- s
  write_tsv(do.call(rbind,status),file.path(out,"R_STUDY_STATUS.tsv"))
}
'''

# Preserve colliding colData ID fields as separate columns. Exact values only.
SAMPLE_FIELDS.update({'cd'+k for k in tuple(SAMPLE_FIELDS)})

def fetch_platform(dest):
    req=urllib.request.Request(GPL_URL,headers={'User-Agent':'P6-source-audit/2.0','Accept':'text/plain, application/octet-stream','Accept-Encoding':'identity'})
    temp=dest.with_suffix('.part');total=0;limit=160*1024*1024
    try:
        with urllib.request.urlopen(req,timeout=120) as r,temp.open('xb') as f:
            u=urllib.parse.urlparse(r.geturl()); q=urllib.parse.parse_qs(u.query)
            if u.scheme!='https' or u.hostname!='www.ncbi.nlm.nih.gov' or u.path!='/geo/query/acc.cgi' or q.get('acc')!=['GPL10558'] or q.get('targ')!=['self'] or q.get('form')!=['text'] or q.get('view')!=['full']:raise ValueError('unexpected annotation redirect')
            cl=r.headers.get('Content-Length')
            if cl and int(cl)>limit:raise ValueError('platform-only response exceeds size cap')
            if r.headers.get('Content-Encoding','identity').lower() not in ('identity',''):raise ValueError('unexpected content encoding')
            while True:
                b=r.read(1024*1024)
                if not b:break
                total+=len(b)
                if total>limit:raise ValueError('platform-only response exceeds size cap')
                f.write(b)
            if cl and total!=int(cl):raise ValueError('incomplete content length')
            meta={'source_url':GPL_URL,'retrieved_url':r.geturl(),'bytes':total,'content_type':r.headers.get('Content-Type',''),'last_modified':r.headers.get('Last-Modified',''),'etag':r.headers.get('ETag',''),'utc':dt.datetime.now(dt.timezone.utc).isoformat()}
        if total==0:raise ValueError('empty platform response')
        temp.rename(dest);return meta
    finally:
        if temp.exists():temp.unlink()

def strict_platform(path,probes,local_map):
    # GEO page describes 48,107 platform rows. Check every row incl. control probes.
    opened=gzip.open if path.name.endswith('.gz') else open
    seen=set();active=False;header=None;end=False;platform_count=0;declared=None
    with opened(path,'rt',encoding='utf-8-sig',errors='strict',newline='') as f:
        for ln in f:
            line=ln.rstrip('\r\n')
            if line.startswith('^PLATFORM = '):
                platform_count+=1
                if line!='^PLATFORM = GPL10558':raise ValueError('wrong platform')
            if line.startswith('^SAMPLE = ') or line.startswith('^SERIES = '):raise ValueError('family data not accepted in R02')
            if line.startswith('!Platform_data_row_count = '):declared=int(line.split(' = ',1)[1])
            if line=='!platform_table_begin':
                if header is not None:raise ValueError('multiple tables')
                header=next(f).rstrip('\r\n').split('\t');active=True;continue
            if line=='!platform_table_end':
                if not active:raise ValueError('unexpected table end')
                active=False;end=True;continue
            if active:
                parts=line.split('\t')
                if len(parts)!=len(header) or 'ID' not in header:raise ValueError('row width or ID schema')
                pid=parts[header.index('ID')]
                if not pid or pid in seen:raise ValueError('missing or repeated platform probe')
                seen.add(pid)
    if platform_count!=1 or not end or active or len(seen)!=48107 or (declared is not None and declared!=len(seen)):raise ValueError('GPL10558 platform row count/integrity mismatch')
    # Existing exact literal mapping parser (unchanged science).
    d=parse_gpl(path,probes,local_map)
    if d['platform_rows']!=len(seen) or sum(d['status_counts'].values())!=len(probes):raise ValueError('mapping count mismatch')
    d.update({'expected_platform_rows':48107,'declared_platform_rows':declared,'local_map_sha256':sha(local_map.read_bytes()),'scope':'historical platform annotation, not a final gene or orthology lock'})
    return d

def shape(s):
    return re.sub(r'[0-9]+','#',re.sub(r'[A-Za-z]+','A',s))[:40] if len(s)<=120 else 'LONG'

def local_meta_audit(paths,rr,dest):
    audit=metadata_audit(paths,rr)
    summaries=[]; vals_by_study=C.defaultdict(set); local=[]
    for p in paths:
        if not p.is_file() or p.suffix.lower() not in ('.csv','.tsv') or p.stat().st_size>20*1024*1024:continue
        with p.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f,delimiter=',' if p.suffix.lower()=='.csv' else '\t'); rows=list(reader)
        if not reader.fieldnames or len(set(reader.fieldnames))!=len(reader.fieldnames):continue
        groups=C.defaultdict(list)
        for r in rows:
            names={study_name(r.get(k) or '') for k in reader.fieldnames if norm_header(k) in STUDY_FIELDS}-{None}
            sk=study_path(p.name)
            if len(names)>1 or (names and sk and sk not in names):continue
            key=next(iter(names),sk)
            if key:groups[key].append(r)
        for key,rs in groups.items():
            cols=[k for k in reader.fieldnames if norm_header(k) in SAMPLE_FIELDS or k=='']
            fields=[]
            for col in cols:
                raw=[str(r.get(col) or '').strip() for r in rs];raw=[x for x in raw if x.lower() not in MISSING];v=set(raw)
                fields.append({'field':col,'present':len(raw),'distinct':len(v),'format_shapes':dict(C.Counter(shape(x) for x in v).most_common(20))})
                if col=='sample_id':vals_by_study[key].update(v)
                # Keep actual candidate pairs only on the local machine.
                for r in rr:
                    for f in ID_FIELDS:
                        value=r[f]
                        if value in v:local.append((p.name,key,col,value,r['project'],r['type'],f,r['donor'],r['sample'],r['specimen']))
            summaries.append({'input':p.name,'study':key,'rows':len(rs),'expected_previous_report_n':EXPECTED_META[key],'n_matches_previous_report':len(rs)==EXPECTED_META[key],'id_fields':fields})
    lp=dest/'LOCAL_LITERAL_LINKS.tsv'
    with lp.open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['input','study','metadata_field','literal_id','project','type','icgc_field','donor','sample','specimen']);w.writerows(local)
    by=[]
    for i,x in enumerate(STUDIES):
        for y in STUDIES[i+1:]:
            if x in vals_by_study and y in vals_by_study:by.append({'study_a':x,'study_b':y,'distinct_sample_label_overlap':len(vals_by_study[x]&vals_by_study[y])})
    audit['table_evidence']=summaries;audit['sample_label_overlap']=by;audit['matched_studies']=sorted({x[1] for x in local});audit['local_candidate_link_count']=len(local);audit['local_candidate_links_sha256']=sha(lp.read_bytes())
    return audit

def run_repair(a):
    a.output.mkdir(parents=True,exist_ok=True);dest=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output)); print('RUN_DIR:',dest,flush=True)
    summary={'status':'HOLD_INCOMPLETE','endpoint_lock':'HOLD','feature_lock':'HOLD','independence_lock':'HOLD','no_modeling':True,'parent_sha256':{'inventory':INV_SHA,'r02':R02_SHA,'provenance':PROV_SHA,'lineage_r01':R01_SHA},'script_sha256':sha(P.Path(__file__).read_bytes()),'steps':{}};errors=[]
    def step(name,fn):
        try:
            result=fn();dump(dest/(name+'.json'),result);state=result.get('status','PASS_EVIDENCE_ONLY');summary['steps'][name]=state;print(name,state,flush=True);return result
        except Exception as e:
            summary['steps'][name]='HOLD';errors.append({'step':name,'error_type':type(e).__name__,'reason':str(e)[:240] if not isinstance(e,KeyError) else 'missing required key'});print(name,'HOLD',type(e).__name__,flush=True);return None
    try:
        for p,h in [(a.inventory,INV_SHA),(a.r02,R02_SHA),(a.provenance,PROV_SHA),(a.lineage,R01_SHA)]:check_zip(p,h)
        with zipfile.ZipFile(a.lineage) as z:
            prev=json.loads(z.read('SUMMARY.json'))
            if prev['local_profiles_sha256']!=PROFILE_SHA:raise ValueError('R01 local profile hash mismatch')
            grade=json.loads(z.read('CLINICAL_GRADE_EVIDENCE.json'));dump(dest/'PRIOR_GRADE_EVIDENCE.json',grade)
        local=a.profiles or a.provenance.parent/'LOCAL_PROFILE_EVIDENCE.json'
        b=local.read_bytes()
        if sha(b)!=PROFILE_SHA:raise ValueError('local profile evidence not byte-identical to R01')
        rr=json.loads(b)
        with zipfile.ZipFile(a.provenance) as z:profile_check(rr,z)
        summary['local_profiles_sha256']=sha(b);summary['steps']['PARENT_AND_LOCAL_PROFILE_BINDING']='PASS_BYTE_BOUND_TO_R01_AND_AGGREGATE_REPLAY';print('PARENT_AND_LOCAL_PROFILE_BINDING PASS',flush=True)
        with zipfile.ZipFile(a.r02) as z:probes=probe_ids(z)
        def gpl():
            path=a.gpl_soft;meta={'mode':'provided_local_source'}
            if path is None:
                if a.offline:raise ValueError('offline; supply --gpl-soft')
                path=dest/'GPL10558_platform_self.soft';meta=fetch_platform(path)
            d=strict_platform(path,probes,dest/'LOCAL_GPL10558_PROBE_MAP.tsv');return dict(status='PASS_LITERAL_MAPPING' if d['exact_probe_matches']==len(probes) else 'HOLD_PARTIAL_PROBE_MAPPING',**d,download=meta)
        step('GPL10558_ANNOTATION',gpl)
        rd=dest/'LOCAL_METAGX';rd.mkdir();rs=dest/'EXPORT_CACHED_METAGX.R';rs.write_text(R_EXPORT,encoding='utf-8')
        def export():
            if a.metadata:return {'status':'USER_SUPPLIED_METADATA_NO_R_EXPORT'}
            exe=a.rscript or shutil.which('Rscript')
            if not exe:raise FileNotFoundError('Rscript not found; supply --rscript')
            with (rd/'R_LOCAL.log').open('x') as log:
                cp=subprocess.run([str(exe),'--vanilla',str(rs),str(rd)],stdout=log,stderr=subprocess.STDOUT,check=False)
            st=rd/'R_STUDY_STATUS.tsv';env=rd/'R_ENV.tsv';cat=rd/'HUB_CATALOG_LOCAL.tsv'
            rows=tsv(st.read_bytes()) if st.is_file() else [] # R write.table quotes are handled by csv
            e=tsv(env.read_bytes()) if env.is_file() else []
            # Public hub resource titles/IDs, package versions, counts only.
            files=[{'name':k+'.tsv','sha256':sha((rd/(k+'.tsv')).read_bytes())} for k in STUDIES if (rd/(k+'.tsv')).is_file()]
            got={r.get('study') for r in rows if r.get('status')=='PASS_CACHED_METADATA'}
            return {'status':'PASS_CACHED_EXPORT' if cp.returncode==0 and got==set(STUDIES) else 'HOLD_PARTIAL_OR_NO_CACHED_EXPORT','r_exit':cp.returncode,'study_status':rows,'environment':e,'metadata_files':files,'hub_catalog_sha256':sha(cat.read_bytes()) if cat.is_file() else None,'public_hub_catalog':tsv(cat.read_bytes()) if cat.is_file() and cat.stat().st_size<=1024*1024 else [],'expected_prior_counts':EXPECTED_META}
        step('METAGX_CACHE_EXPORT',export)
        paths=list(a.metadata) or [rd/(k+'.tsv') for k in STUDIES if (rd/(k+'.tsv')).is_file()]
        def link():
            d=local_meta_audit(paths,rr,dest)
            present={x['study'] for x in d['table_evidence'] if x['id_fields']}
            d['status']='CANDIDATE_MATCH_EVIDENCE_HOLD_IDENTITY_LOCK' if present==set(STUDIES) and d['local_candidate_link_count'] else 'HOLD_INCOMPLETE_OR_NO_LITERAL_LINKS'
            return d
        step('METAGX_LITERAL_LINKAGE',link)
        summary['status']='PASS_RECOVERY_EVIDENCE_HOLD_SCIENTIFIC_LOCKS' if not errors and not any(x.startswith('HOLD') for x in summary['steps'].values()) else 'PARTIAL_RECOVERY_HOLD_LOCKS'
    except Exception as e:
        errors.append({'step':'PARENT_OR_PROFILE','error_type':type(e).__name__,'reason':str(e)[:240]});print('PARENT_OR_PROFILE HOLD',type(e).__name__,flush=True)
    summary['errors']=len(errors);dump(dest/'SUMMARY.json',summary);dump(dest/'ERRORS.json',errors);(dest/'SCRIPT.py').write_bytes(P.Path(__file__).read_bytes())
    zp=dest/(dest.name+'_review.zip')
    with zipfile.ZipFile(zp,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n in ['SUMMARY.json','ERRORS.json','PRIOR_GRADE_EVIDENCE.json','GPL10558_ANNOTATION.json','METAGX_CACHE_EXPORT.json','METAGX_LITERAL_LINKAGE.json','EXPORT_CACHED_METAGX.R','SCRIPT.py']:
            if (dest/n).is_file():z.write(dest/n,n)
    print('REVIEW_ZIP:',zp,flush=True);print('STATUS:',summary['status'],flush=True);return 0 if summary['status'].startswith('PASS') else 2

class RepairTests(Tests):
    def test_platform_full_count(self):
        with tempfile.TemporaryDirectory() as t:
            p=P.Path(t); f=p/'g.soft'
            with f.open('w') as o:
                o.write('^PLATFORM = GPL10558\n!Platform_data_row_count = 48107\n!platform_table_begin\nID\tEntrez_Gene_ID\tRefSeq_ID\tSymbol\tSEQUENCE\n')
                for i in range(48107):o.write(f'ILMN_{i}\t1\tNM_1\tA\tAC\n')
                o.write('!platform_table_end\n')
            a=strict_platform(f,{'ILMN_1','ILMN_2'},p/'map.tsv');self.assertEqual(a['exact_probe_matches'],2);self.assertEqual(a['platform_rows'],48107)
            with f.open('a') as o:o.write('^SAMPLE = GSM1\n')
            self.assertRaises(ValueError,strict_platform,f,{'ILMN_1'},p/'bad.tsv')
    def test_link_local_only(self):
        with tempfile.TemporaryDirectory() as t:
            p=P.Path(t);f=p/'ICGCMICRO.tsv';f.write_text('study\tsample_id\tcd_sample_id\nICGCMICRO\tX123\tS999\n')
            rr=[dict(project='PACA-AU',type='exp_array',donor='D',sample='S999',specimen='SP',submitted_donor='P1',submitted_sample='X123')]
            a=local_meta_audit([f],rr,p);self.assertEqual(a['local_candidate_link_count'],2);self.assertNotIn('X123',json.dumps(a));self.assertNotIn('S999',json.dumps(a));self.assertTrue((p/'LOCAL_LITERAL_LINKS.tsv').is_file())
    def test_truncated_platform(self):
        with tempfile.TemporaryDirectory() as t:
            p=P.Path(t);f=p/'g.soft';f.write_text('^PLATFORM = GPL10558\n!platform_table_begin\nID\tEntrez_Gene_ID\tRefSeq_ID\tSymbol\tSEQUENCE\nILMN_1\t1\t\t\tAA\n!platform_table_end\n');self.assertRaises(ValueError,strict_platform,f,{'ILMN_1'},p/'bad.tsv')

def main_repair():
    h=P.Path.home();p=argparse.ArgumentParser(description='R02 platform-only and cached MetaGx identity evidence recovery; no models or scientific locks')
    for name,file,root in [('inventory',INV,'P6_ICGC_R28_FULL_INVENTORY_RUNS'),('r02',R02,'P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS'),('provenance',PROV,'P6_ICGC_R28_ENDPOINT_PROVENANCE_RUNS'),('lineage',R01,'P6_ICGC_R28_LINEAGE_ANNOTATION_RUNS')]:p.add_argument('--'+name,type=P.Path,default=locate(file,root))
    p.add_argument('--profiles',type=P.Path);p.add_argument('--metadata',type=P.Path,action='append',default=[]);p.add_argument('--rscript');p.add_argument('--gpl-soft',type=P.Path);p.add_argument('--offline',action='store_true');p.add_argument('--output',type=P.Path,default=h/'P6_ICGC_R28_LINEAGE_ANNOTATION_RUNS');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(RepairTests))
        if not r.wasSuccessful():return 2
        parents=[(a.inventory,INV_SHA),(a.r02,R02_SHA),(a.provenance,PROV_SHA),(a.lineage,R01_SHA)]
        if all(q.is_file() for q,s in parents):
            for q,s in parents:check_zip(q,s)
            with zipfile.ZipFile(a.r02) as z:print('PARENT_ARCHIVES_AND_PROBES_PASS:',len(probe_ids(z)))
        else:print('PARENT CHECK NOT RUN: exact archives not found')
        print('R runtime and live NCBI response not exercised by self-test');return 0
    return run_repair(a)
if __name__=='__main__':sys.exit(main_repair())
