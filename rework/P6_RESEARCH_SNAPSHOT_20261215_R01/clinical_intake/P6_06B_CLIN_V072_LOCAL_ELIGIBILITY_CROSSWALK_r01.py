#!/usr/bin/env python3
"""V072 bounded clinical crosswalk evidence; read-only, offline, no fitting or R execution.
Patient-level records remain local. Eligibility is never cleared by this tool.
Optional --metadata-dir: trusted, cached-only export produced by LOCAL_EXPORT_METAGX.R.
"""
import argparse, collections as C, csv, datetime as dt, hashlib, io, json, math, os, re, tempfile, unittest, zipfile
from pathlib import Path
PREFIX='P6_06B_CLIN_V072_LOCAL_ELIGIBILITY_CROSSWALK'
STUDIES={'ICGCMICRO':265,'PCSI':210,'TCGA':146,'UNC':125,'E.MTAB.386':129,'GSE13876':157,'GSE26712':195,'GSE32062':260,'GSE9891':285,'TCGAOVARIAN':578}
PLAN={'ICGCMICRO':(265,160),'PCSI':(130,93),'TCGA':(144,75),'UNC':(123,83),'E.MTAB.386':(127,72),'GSE13876':(157,113),'GSE26712':(185,129),'GSE32062':(258,120),'GSE9891':(221,109),'TCGAOVARIAN':(438,244)}
ICGC_SHA={'ICGCMICRO':'a965f983fc8b2a352b2c8119152ecc66dc6a328a1fc64c71f688e4663b441fdb','PCSI':'96dbd06e2b97ce42a69ee15331d21e3dbb5ec4a557cfa37e913beee29225b341'}
PROFILE_SHA='b1cd8e03e2041af59907e8e2f4fb6eae296ea4f8bc45a983e2cb91bf3358dc0e'
REG_SHA='f07aa8cdd701ad6b8f42ef6dbbe4b91181a6b94e4933fba81f64c84d350ab267'
V070_SHA='f6f49a88d618d2e835586a84ed9c10135bc7bbe2019faf0ecae45ecd5305ddfb'
CDR_SHA='d03be53aa81c1d1e4e095db4be3e7b2577010db314971d2f273450802ca1422d'
CDR_CSV_SHA='b6cf389d5e6edca4a4899f24af5c2c5ccc1ce87e3696a96e930ab14f4bfdc214'
V064_SHA='32101ddbed7334326464cd6d34bdcfb5a3c431c70bf92001de216452d23849be'
V066_SHA='f22f519ed4529ba15e9d13be1b5cfbca28ee61c952773bc3d9d54fa8015649de'
V067_SHA='2b0280c29f2b06b53716cce879dd3de74002fd11d2c19ad1db741378ed62f81a'
NEXT={'ICGCMICRO':'Verify pretreatment baseline and exact specimen; retain only one representation.', 'PCSI':'Resolve origin/censoring and material; no automatic choice of endpoint.', 'TCGA':'Confirm exact specimen against V070 and clinical baseline; CDR patient match alone is insufficient.', 'UNC':'Join primary GSE71729 patient/sample table, exclude metastatic and normal specimens; confirm OS.', 'E.MTAB.386':'Join mRNA SDRF and primary clinical sample evidence; resolve technical replicates/alias.', 'GSE13876':'Cause-specific endpoint; not used for primary all-cause OS without independently recovered OS.', 'GSE26712':'Join tumor sample IDs to primary untreated HGSOC, OS and duplicate evidence.', 'GSE32062':'Resolve platform-scoped registry and both sides of flagged duplicate components; exclude primary if unresolved.', 'GSE9891':'Confirm sampled tissue site separately from primary disease site, grade, stage and OS.', 'TCGAOVARIAN':'Resolve all duplicate components, CDR redactions and exact primary specimen; verify HGSOC.'}
R_EXPORT=r'''# Do not execute in the affected R runtime. Use only independently vetted R and cached data.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==1L)
out <- args[[1]]
if (dir.exists(out)) stop("Output directory already exists; choose a new directory")
dir.create(out,recursive=TRUE,mode="0700")
suppressPackageStartupMessages({library(ExperimentHub);library(SummarizedExperiment);library(Biobase)})
keys <- c("ICGCMICRO","PCSI","TCGA","UNC","E.MTAB.386","GSE13876","GSE26712","GSE32062","GSE9891","TCGAOVARIAN")
expected <- c(265L,210L,146L,125L,129L,157L,195L,260L,285L,578L)
names(expected) <- keys
norm <- function(x) { x <- sub("[.](rds|rda|RData)([.]gz)?$","",basename(x),ignore.case=TRUE); x <- sub("([_.]?(SumExp|SummarizedExperiment|eset|ExpressionSet))$","",x,ignore.case=TRUE); toupper(gsub("[^[:alnum:]]","",x)) }
write_tsv <- function(x,p) write.table(x,p,sep="\t",row.names=FALSE,col.names=TRUE,quote=TRUE,qmethod="double",na="",fileEncoding="UTF-8")
eh <- ExperimentHub(localHub=TRUE)
ph <- query(eh,"MetaGxPancreas"); oh <- query(eh,"MetaGxOvarian")
ver <- function(p) if(requireNamespace(p,quietly=TRUE)) as.character(packageVersion(p)) else "missing"
write_tsv(data.frame(key=c("snapshot","R","ExperimentHub","MetaGxPancreas","MetaGxOvarian"),value=c(as.character(snapshotDate(eh)),R.version.string,ver("ExperimentHub"),ver("MetaGxPancreas"),ver("MetaGxOvarian"))),file.path(out,"ENV.tsv"))
status <- list()
for(k in keys) {
 s <- data.frame(study=k,status="HOLD",hub_id="",n=NA_integer_)
 tryCatch({
  h <- if(k %in% keys[1:4]) ph else oh
  titles <- as.character(mcols(h)$title); hit <- which(norm(titles)==norm(k))
  if(length(hit)!=1L) stop("Missing or ambiguous exact resource title")
  s$hub_id <- names(h)[hit]; o <- h[[s$hub_id]]
  if(is(o,"SummarizedExperiment")) { cd <- as.data.frame(colData(o)); labs <- colnames(o) }
  else if(is(o,"ExpressionSet")) { cd <- as.data.frame(pData(o)); labs <- sampleNames(o) }
  else stop("Unexpected resource class")
  stopifnot(length(labs)==expected[[k]],nrow(cd)==length(labs),identical(rownames(cd),labs),!anyNA(labs),all(nzchar(labs)),!anyDuplicated(labs))
  x <- data.frame(assay_label=labs,stringsAsFactors=FALSE,check.names=FALSE)
  for(i in seq_along(cd)) { v <- cd[[i]]; if(is.atomic(v)&&is.null(dim(v))&&length(v)==length(labs)) { nm <- paste0("cd_",names(cd)[i]); stopifnot(!nm %in% names(x)); x[[nm]] <- as.character(v) } }
  write_tsv(x,file.path(out,paste0(k,"_clinical.tsv")))
  s$n <- nrow(x); s$status <- "PASS_CACHED_METADATA_ONLY"
  rm(o,cd,x); invisible(gc())
 },error=function(e){message(k,": ",conditionMessage(e))})
 status[[k]] <- s; write_tsv(do.call(rbind,status),file.path(out,"STATUS.tsv"))
}
'''
def req(b,s):
 if not b: raise ValueError(s)
def sha(b):return hashlib.sha256(b).hexdigest()
def file_sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def norm(k):return re.sub('[^a-z0-9]','',k.lower().removeprefix('cd_'))
def table(b,delimiter='\t'):
 r=csv.DictReader(io.StringIO(b.decode('utf-8-sig'),newline=''),delimiter=delimiter)
 req(r.fieldnames and len(set(r.fieldnames))==len(r.fieldnames),'BAD_TABLE_HEADER')
 rows=list(r);req(all(None not in x and None not in x.values() for x in rows),'BAD_TABLE_WIDTH');return rows

def write_tsv(p,rows):
 if not rows:return
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fields,delimiter='\t');w.writeheader();w.writerows(rows)
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def checked(p,h):req(p.is_file() and file_sha(p)==h,'INPUT_MISSING_OR_SHA_MISMATCH');return p.read_bytes()
def find_checked(paths,h):
 for p in paths:
  if p.is_file() and file_sha(p)==h:return p
 raise ValueError('INPUT_MISSING_OR_SHA_MISMATCH')
def zip_checked(p,h):
 b=checked(p,h);z=zipfile.ZipFile(io.BytesIO(b));req(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'ZIP_INTEGRITY');return z

def field(rows,names,required=True):
 if not rows:return None
 keys=[k for k in rows[0] if norm(k) in names]
 if len(keys)==1:return keys[0]
 if required:raise ValueError('FIELD_MISSING_OR_AMBIGUOUS')
 return None
def valid_time(x):
 try:return math.isfinite(float(x)) and float(x)>0
 except (ValueError,TypeError):return False

def event(x):return {'deceased':1,'dead':1,'living':0,'alive':0}.get(str(x).strip().lower())
def meta_load(p,study,expected=None):
 rows=table(p.read_bytes());n=STUDIES[study] if expected is None else expected
 req(len(rows)==n and all(r.get('assay_label') for r in rows) and len({r['assay_label'] for r in rows})==n,'METADATA_ROSTER_MISMATCH');return rows

def basic(rows):
 s=field(rows,{'vitalstatus'},False);t=field(rows,{'daystodeath'},False); counts=None
 if s and t:
  c=C.Counter(event(r[s]) for r in rows if valid_time(r[t]) and event(r[s]) is not None);counts={'positive_time_known_label':sum(c.values()),'deceased_label':c[1],'alive_label':c[0]}
 return {'rows':len(rows),'field_names':list(rows[0]),'label_counts_not_eligibility':counts}
ID_NAMES={'assaylabel','uniquepatientid','patientid','patientidentifier','sampleid','samplename','samplelabel','patientbarcode','samplebarcode','barcode','geoaccession','gsm','accession','sampleaccession','specimenid','submittedsampleid','submittedpatientid','donorid','originalsampleid','originalpatientid','sample','patient','id'}
TCGA_RE=re.compile(r'(?<![A-Z0-9])TCGA[-.]([A-Z0-9]{2})[-.]([A-Z0-9]{4})(?:[-.]([0-9]{2}[A-Z])(?=$|[^A-Z0-9]))?(?![A-Z0-9])',re.I)
GSM_RE=re.compile(r'(?<![A-Z0-9])GSM[0-9]+(?![A-Z0-9])',re.I)

def identity_vals(r):return [v for k,v in r.items() if norm(k) in ID_NAMES and v]
def tcga_ids(r):
 pat=set();spec=set()
 for v in identity_vals(r):
  for m in TCGA_RE.finditer(v.upper()):
   p='TCGA-'+m[1]+'-'+m[2];pat.add(p)
   if m[3]:spec.add(p+'-'+m[3])
 return pat,spec

def gsm_ids(r):return {m.group().upper() for v in identity_vals(r) for m in GSM_RE.finditer(v)}
def platform_ids(r):
 vals=[v for k,v in r.items() if norm(k) in {'platform','platformid','platformaccession','gpl','gplid','geoplatform'}]
 return {m.group().upper() for v in vals for m in re.finditer(r'(?<![A-Z0-9])GPL[0-9]+(?![A-Z0-9])',v,re.I)}
def duplicate_hints(rows):
 # Candidate graph only: retain both flagged and any reachable explicit counterparts.
 # Never interpret different TCGA barcodes as proof of different patients when flagged.
 cols=[k for k in rows[0] if norm(k) in {'duplicate','duplicates','duplicateof','duplicated','duplicateid','duplicatesample','duplicatesampleid','duplicatedsample','dupid'}] if rows else []
 index=C.defaultdict(set)
 for i,r in enumerate(rows):
  p,s=tcga_ids(r)
  for tok in p|s|gsm_ids(r):index[tok].add(i)
  for v in identity_vals(r):index[v.strip().upper()].add(i)
 flagged=set();neighbours=set();links=[]
 for i,r in enumerate(rows):
  for col in cols:
   v=r[col].strip()
   if v.lower() in {'','na','nan','n/a','null','none','false','0','no'}:continue
   flagged.add(i);p,s=tcga_ids({'assay_label':v});tokens=p|s|gsm_ids({'assay_label':v})|{v.upper()}
   hits=set().union(*(index.get(t,set()) for t in tokens))-{i};neighbours.update(hits)
   links.append({'flagged_assay_label':r['assay_label'],'n_candidate_counterparts':len(hits),'counterpart_assay_labels':'|'.join(rows[j]['assay_label'] for j in sorted(hits))})
 return {'duplicate_fields_found':len(cols),'flagged_rows':len(flagged),'flag_or_neighbour_rows':len(flagged|neighbours),'flagged_rows_without_candidate':sum(x['n_candidate_counterparts']==0 for x in links)},flagged|neighbours,links
def icgc_join(rows,profiles,study):
 proj,typ=('PACA-AU','exp_array') if study=='ICGCMICRO' else ('PACA-CA','exp_seq')
 idx=C.defaultdict(list)
 for r in profiles:
  if r['project']==proj and r['type']==typ and r['submitted_donor']:idx[r['submitted_donor']].append(r)
 cnt=C.Counter();local=[]
 for r in rows:
  lab=r['assay_label'];pp=idx.get(lab,[]);donors={x['donor'] for x in pp};d={'assay_label':lab,'n_profiles':len(pp),'n_donors':len(donors),'status':'HOLD_NOT_MATCHED'}
  if len(donors)==1:
   cnt['unique_donor_match']+=1;d['icgc_donor']=next(iter(donors));d['status']='HOLD_BASELINE_AND_SPECIMEN'
   solid=[x for x in pp if x['specimen_type']=='Primary tumour - solid tissue' and x['histology']==('Pancreatic Ductal Adenocarcinoma' if study=='ICGCMICRO' else '8500/3')]
   prim=[x for x in pp if x['specimen_type'] in ('Primary tumour - solid tissue','Primary tumour - other') and x['histology']==('Pancreatic Ductal Adenocarcinoma' if study=='ICGCMICRO' else '8500/3')]
   for name,g in [('solid',solid),('primary_including_other',prim)]:
    cnt[name+'_donors']+=bool(g);cnt[name+'_unique_profile']+=len(g)==1
    if len(g)==1 and g[0]['endpoint_flag'] in ('alive_positive','death_positive'):
     cnt[name+'_unique_clean_icgc_endpoint']+=1;cnt[name+'_clean_event']+=g[0]['endpoint_flag']=='death_positive';cnt[name+'_clean_censor']+=g[0]['endpoint_flag']=='alive_positive'
   d['solid_candidate_profiles']=len(solid);d['primary_candidate_profiles']=len(prim)
  elif donors:cnt['ambiguous_donor']+=1;d['status']='HOLD_AMBIGUOUS_DONOR'
  else:cnt['unmatched']+=1
  local.append(d)
 return dict(cnt),local

def parse_registry(b):
 text=b.decode('utf-8');m=re.search(r'(?m)^duplicates\s*<-\s*c\((.*?)\)\s*$',text,re.S|re.M);req(m is not None,'REGISTRY_DUPLICATES_BLOCK'); entries=re.findall(r'"([^"\r\n]+)"',m.group(1));req(len(entries)==292 and len(set(entries))==292,'REGISTRY_COUNT');g=[x.split(':',1)[1] for x in entries if re.fullmatch(r'GSE32062\.GPL6480_eset:GSM\d+',x)];req(len(g)==81 and len(set(g))==81,'REGISTRY_GSE32062_COUNT');return g,entries

def gse_join(rows,registry):
 gs=[gsm_ids(r) for r in rows];idx=C.defaultdict(set)
 for i,ids in enumerate(gs):
  for token in ids:idx[token].add(i)
 c=C.Counter();local=[]
 for token in registry:
  matches=idx.get(token,set());x={'registry_gsm':token,'n_local_rows':len(matches),'status':'UNMATCHED'}
  if len(matches)==1:
   i=next(iter(matches));x['assay_label']=rows[i]['assay_label'];p=platform_ids(rows[i]);
   if len(gs[i])!=1:x['status']='AMBIGUOUS_SAMPLE_TOKENS'
   elif p=={'GPL6480'}:x['status']='EXACT_GSM_PLATFORM_MATCH_QUARANTINE_CANDIDATE'
   elif not p:x['status']='EXACT_GSM_PLATFORM_UNVERIFIED'
   else:x['status']='PLATFORM_CONFLICT_OR_AMBIGUOUS'
  elif matches:x['status']='AMBIGUOUS_LOCAL_ROWS'
  c[x['status']]+=1;local.append(x)
 return dict(c),local

def paad_join(rows,public):
 ix={r['patient_barcode']:r for r in public};req(len(ix)==len(public)==150,'PAAD_SOURCE_COUNT');c=C.Counter();local=[]
 pp=[tcga_ids(r) for r in rows];freq=C.Counter(next(iter(p)) for p,s in pp if len(p)==1)
 for r,(p,s) in zip(rows,pp):
  x={'assay_label':r['assay_label'],'status':'HOLD_NO_UNAMBIGUOUS_BARCODE'}
  if len(p)==1:
   pat=next(iter(p));x['patient_barcode']=pat
   if pat in ix:
    a=ix[pat];c['unique_patient_id_source_match']+=1; x['status']='PATIENT_MATCH_SPECIMEN_UNVERIFIED';x['source_tumor_sample_id']=a['tumor_sample_id'];exact=s=={a['tumor_sample_id']};c['exact_specimen_token_match']+=exact;c['multiple_local_profiles_for_patient']+=freq[pat]>1
    if exact and freq[pat]==1 and a['strict_central_ductal_sensitivity_candidate']=='1':
     c['exact_specimen_unique_profile_strict_cdr_candidate']+=1;c['strict_candidate_events']+=a['cdr_OS']=='1';c['strict_candidate_censors']+=a['cdr_OS']=='0';x['status']='HOLD_BASELINE_AND_REMAINING_ELIGIBILITY'
    elif s and not exact:x['status']='HOLD_SPECIMEN_MISMATCH_OR_AMBIGUITY'
   else:x['status']='NOT_IN_AUTHOR_PATIENT_WHITELIST'
  c[x['status']]+=1;local.append(x)
 return dict(c),local

def cdr_ov(b):
 rows=table(b,',');p=field(rows,{'bcrpatientbarcode'});typ=field(rows,{'type','cancertype','project','projectcode','studydisease'});ev=field(rows,{'os'});tm=field(rows,{'ostime'});ov=[r for r in rows if r[typ] in ('OV','TCGA-OV')];req(len(ov)==587,'CDR_OV_COUNT');ix={r[p]:r for r in ov};req(len(ix)==587,'CDR_OV_DUPLICATE')
 # A column with exactly the known source flag count is required; no guessing from endpoints.
 cand=[]
 for k in ov[0]:
  if norm(k) in {'redacted','redaction','redactionflag','redactedflag','annotation','annotations','patientannotation','patientredaction'}:
   vals={r[k].strip().lower() for r in ov};red=[r for r in ov if r[k].strip().lower()=='redacted']
   if len(red)==45:cand.append((k,{r[p] for r in red}))
 req(cand and all(x[1]==cand[0][1] for x in cand),'CDR_REDACTION_FIELD_UNVERIFIED');red=cand[0][1];good={r[p]:int(r[ev]) for r in ov if r[p] not in red and r[ev] in ('0','1') and valid_time(r[tm])};req(len(good)==538 and sum(good.values())==322,'CDR_OV_SOURCE_COUNTS_MISMATCH');return ix,red,good

def ov_join(rows,ix,red,good,quarantine=None):
 quarantine=set() if quarantine is None else quarantine
 pp=[tcga_ids(r) for r in rows];freq=C.Counter(next(iter(p)) for p,s in pp if len(p)==1);cnt=C.Counter();local=[]
 for i,(r,(p,s)) in enumerate(zip(rows,pp)):
  d={'assay_label':r['assay_label'],'status':'HOLD_NO_UNAMBIGUOUS_BARCODE'}
  if len(p)==1:
   pat=next(iter(p));d['patient_barcode']=pat
   if pat in ix:
    cnt['cdr_patient_match']+=1;cnt['multiple_local_profiles_for_patient']+=freq[pat]>1
    if pat in red:d['status']='REDACTED_QUARANTINE'
    elif freq[pat]>1:d['status']='DUPLICATE_PATIENT_QUARANTINE_CANDIDATE'
    elif i in quarantine:d['status']='FLAG_OR_NEIGHBOUR_QUARANTINE_CANDIDATE'
    elif pat in good:d['status']='HOLD_SPECIMEN_DUPLICATE_AND_HISTOLOGY';cnt['unique_barcode_positive_cdr_candidate']+=1;cnt['candidate_events']+=good[pat];cnt['candidate_censors']+=1-good[pat]
    else:d['status']='HOLD_INVALID_CDR_OS'
   else:d['status']='NOT_IN_CDR_OV'
  cnt[d['status']]+=1;local.append(d)
 return dict(cnt),local

def run(a):
 os.umask(0o077);home=Path.home();base=a.output;base.mkdir(parents=True,exist_ok=True);run=Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=base));print('RUN_DIR:',run,flush=True)
 local=run/'LOCAL_PRIVATE';local.mkdir();(run/'LOCAL_EXPORT_METAGX.R').write_text(R_EXPORT,encoding='utf-8');(run/'SCRIPT.py').write_bytes(Path(__file__).read_bytes());errors=[];sources={};results={};md={};inputroot=home/'P6_NEW_BENCHMARK_RUNS';dl=home/'Downloads'
 def step(name,fn):
  try:return fn()
  except Exception as e:
   errors.append({'step':name,'exception_type':type(e).__name__,'code':str(e) if re.fullmatch('[A-Z0-9_]+',str(e)) else 'SEE_LOCAL_ERRORS'});
   with (local/'ERRORS.txt').open('a') as f:f.write(name+': '+repr(e)+'\n')
   return None
 def get(name,paths,h):
  p=find_checked(paths,h);sources[name]={'sha256':h,'bytes':p.stat().st_size};return p
 for v,h in [('064',V064_SHA),('066',V066_SHA),('067',V067_SHA)]:
  step('V'+v,lambda v=v,h=h:get('V'+v,sorted(inputroot.glob('P6_06B_CLIN_V'+v+'*/*_review.zip')),h))
 for k in STUDIES:
  def recover(k=k):
   if k in ICGC_SHA:
    p=get(k+'_old_metadata',sorted((home/'P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE_RUNS').glob('*/LOCAL_CLINICAL/'+k+'_clinical.tsv')),ICGC_SHA[k]);return meta_load(p,k)
   req(a.metadata_dir is not None,'NO_TRUSTED_METADATA_EXPORT');p=a.metadata_dir/(k+'_clinical.tsv');req(p.is_file(),'METADATA_FILE_MISSING');rr=meta_load(p,k);sources[k+'_new_metadata']={'sha256':file_sha(p),'bytes':p.stat().st_size,'provenance':'USER_SUPPLIED_LOCAL_EXPORT_NOT_HISTORICAL_HASH_LOCKED'};return rr
  rr=step(k+'_metadata',recover);r={'prior_planning_rows':PLAN[k][0],'prior_planning_death_labels':PLAN[k][1],'metadata_status':'HOLD' if rr is None else 'PASS_ROSTER_SHAPE_EVIDENCE','eligibility':'HOLD_NOT_USED','next_evidence':NEXT[k],'eligible_n':None,'eligible_events':None,'eligible_censors':None}
  if k=='GSE13876':r['eligibility']='HOLD_ENDPOINT_MISMATCH_NOT_USED'
  if rr is not None:md[k]=rr;r.update(basic(rr))
  results[k]=r
 duplicate_quarantine={}
 for k,rr in md.items():
  ag,q,links=duplicate_hints(rr);results[k]['duplicate_hint_evidence']=ag;duplicate_quarantine[k]=q;write_tsv(local/(k+'_DUPLICATE_HINTS.tsv'),links)
 profile=step('ICGC_PROFILES',lambda:get('ICGC_PROFILES',sorted((home/'P6_ICGC_R28_ENDPOINT_PROVENANCE_RUNS').glob('*/LOCAL_PROFILE_EVIDENCE.json')),PROFILE_SHA))
 if profile:
  def load_profiles():
   rr=json.loads(profile.read_bytes());req(len(rr)==736,'ICGC_PROFILE_COUNT');return rr
  pr=step('ICGC_PROFILE_SCHEMA',load_profiles)
  if pr:
   for k,expected in [('ICGCMICRO',265),('PCSI',188)]:
    if k in md:
     def join(k=k,expected=expected):
      ag,rows=icgc_join(md[k],pr,k);req(ag.get('unique_donor_match')==expected,'ICGC_PRIOR_MATCH_COUNT_CHANGED');write_tsv(local/(k+'_R28_LINKAGE.tsv'),rows);results[k]['source_crosswalk_evidence']=ag
     step(k+'_ICGC_JOIN',join)
 reg=step('PINNED_REGISTRY',lambda:get('PINNED_REGISTRY',sorted(inputroot.glob('P6_06B_CLIN_V067*/patientselection.config.local')),REG_SHA))
 if reg:
  def registry_join():
   tokens,entries=parse_registry(reg.read_bytes());results['GSE32062']['pinned_platform_registry_entries']=len(tokens)
   if 'GSE32062' in md:
    ag,rows=gse_join(md['GSE32062'],tokens);results['GSE32062']['source_crosswalk_evidence']=ag;write_tsv(local/'GSE32062_REGISTRY_JOIN.tsv',rows)
  step('REGISTRY_LITERAL_PARSE_AND_JOIN',registry_join)
 v070=step('V070',lambda:get('V070',sorted(dl.glob('P6_06B_CLIN_V070_PAAD_FREEZE_CDR_CROSSWALK_r01*.zip')),V070_SHA))
 if v070:
  def v070_join():
   with zip_checked(v070,V070_SHA) as z:public=table(z.read('PAAD_AUTHOR_FREEZE_CDR_CROSSWALK.tsv'))
   req(len(public)==150 and len({x['patient_barcode'] for x in public})==150,'PAAD_SOURCE_COUNT');results['TCGA']['public_author_specimens']=len(public)
   if 'TCGA' in md:
    ag,rows=paad_join(md['TCGA'],public);results['TCGA']['source_crosswalk_evidence']=ag;write_tsv(local/'TCGA_PAAD_JOIN.tsv',rows)
  step('PAAD_SOURCE_AND_JOIN',v070_join)
 cdr=step('CDR_ARCHIVE',lambda:get('CDR_ARCHIVE',sorted(dl.glob('P6_TCGA_CDR_PAAD_OV_EXTRACT_R01*zip'))+sorted(inputroot.glob('*/P6_TCGA_CDR_PAAD_OV_EXTRACT_R01*zip')),CDR_SHA))
 if cdr:
  def ov_cdr_join():
   with zip_checked(cdr,CDR_SHA) as z:b=z.read('P6_TCGA_CDR_PAAD_OV.csv');req(sha(b)==CDR_CSV_SHA,'CDR_CSV_SHA')
   ix,red,good=cdr_ov(b);results['TCGAOVARIAN']['cdr_source_counts']={'patients':len(ix),'redacted':len(red),'positive_binary_unredacted':len(good)}
   if 'TCGAOVARIAN' in md:
    ag,rows=ov_join(md['TCGAOVARIAN'],ix,red,good,duplicate_quarantine.get('TCGAOVARIAN')); results['TCGAOVARIAN']['source_crosswalk_evidence']=ag;write_tsv(local/'TCGA_OV_JOIN.tsv',rows)
  step('CDR_OV_SOURCE_AND_JOIN',ov_cdr_join)
 summary={'status':'PARTIAL_LOCAL_CROSSWALK_EVIDENCE_HOLD_ELIGIBILITY_AND_SECURITY','metadata_loaded':len(md),'planned_candidates':10,'clinical_fit_authorized':False,'no_R_execution':True,'no_network':True,'no_modeling':True,'no_repository_writes':True,'eligible_lineages':None,'sources':sources,'errors_or_holds':errors,'cohorts':results,'script_sha256':file_sha(run/'SCRIPT.py'),'local_file_hashes':{p.name:file_sha(p) for p in local.glob('*.tsv')},'notes':['No patient-level data exported; joins are evidence only, not sample authorization.','No finite counts or absence of overlap inferred for missing sources.','The R exporter is saved as text for later independently vetted compute only; this Python script never executes R.','Unresolved sample time, histology, duplicate components, and source lineages still require adjudication.']}
 dump(run/'SUMMARY.json',summary);dump(run/'ERRORS.json',errors);write_tsv(run/'COHORT_STATUS.tsv',[{'study':k,'metadata_status':v['metadata_status'],'primary_status':v['eligibility'],'prior_planning_rows':v['prior_planning_rows'],'prior_planning_death_labels':v['prior_planning_death_labels'],'local_metadata_rows':v.get('rows',''),'eligible_n':'','eligible_events':'','next_evidence':v['next_evidence']} for k,v in results.items()]);public=['SUMMARY.json','ERRORS.json','COHORT_STATUS.tsv','SCRIPT.py','LOCAL_EXPORT_METAGX.R'];(run/'SHA256SUMS.txt').write_text(''.join(file_sha(run/n)+'  '+n+'\n' for n in public));zp=run/(run.name+'_review.zip')
 with zipfile.ZipFile(zp,'x',zipfile.ZIP_DEFLATED) as z:
  for n in public+['SHA256SUMS.txt']:z.write(run/n,n)
 print('METADATA_LOADED:',len(md),'/ 10');print('STATUS:',summary['status']);print('REVIEW_ZIP:',zp)

class Tests(unittest.TestCase):
 def test_barcode(self):self.assertEqual(tcga_ids({'assay_label':'TCGA.2J.AAB1.01A','cd_patient_id':'TCGA-2J-AAB1'}),({'TCGA-2J-AAB1'},{'TCGA-2J-AAB1-01A'}))
 def test_barcode_ambiguous(self):self.assertEqual(len(tcga_ids({'assay_label':'TCGA.2J.AAB1','cd_patient_id':'TCGA-2J-AAB4'})[0]),2)
 def test_gsm(self):self.assertEqual(gsm_ids({'assay_label':'GPL6480_GSM794865','cd_duplicate':'GSM1'}),{'GSM794865'})
 def test_gsm_platform(self):
  r={'assay_label':'GSM794865','cd_platform':'GPL6480'};c,_=gse_join([r],['GSM794865','GSM123']);self.assertEqual(c,{'EXACT_GSM_PLATFORM_MATCH_QUARANTINE_CANDIDATE':1,'UNMATCHED':1});c,_=gse_join([{'assay_label':'GSM794865'}],['GSM794865']);self.assertIn('EXACT_GSM_PLATFORM_UNVERIFIED',c)
 def test_gsm_multi(self):self.assertEqual(gse_join([{'assay_label':'x_GSM1'},{'assay_label':'y_GSM1'}],['GSM1'])[0],{'AMBIGUOUS_LOCAL_ROWS':1})
 def test_icgc(self):
  r={'project':'PACA-AU','type':'exp_array','submitted_donor':'D','donor':'DO1','specimen_type':'Primary tumour - solid tissue','histology':'Pancreatic Ductal Adenocarcinoma','endpoint_flag':'death_positive'};c,_=icgc_join([{'assay_label':'D'},{'assay_label':'E'}],[r],'ICGCMICRO');self.assertEqual(c['solid_unique_clean_icgc_endpoint'],1);self.assertEqual(c['unmatched'],1)
 def test_ov(self):
  p='TCGA-AB-1234';rows=[{'assay_label':p+'-01A'},{'assay_label':p+'-01B'}];c,_=ov_join(rows,{p:{}},set(),{p:1});self.assertEqual(c['DUPLICATE_PATIENT_QUARANTINE_CANDIDATE'],2);self.assertNotIn('candidate_events',c)
 def test_redaction(self):
  p='TCGA-AB-1234';c,_=ov_join([{'assay_label':p}],{p:{}},{p},{p:1});self.assertEqual(c['REDACTED_QUARANTINE'],1)
 def test_missing_endpoint(self):self.assertIsNone(basic([{'assay_label':'X','cd_vital_status':'alive'}])['label_counts_not_eligibility'])
 def test_flag_pair(self):
  a='TCGA-AB-1234';b='TCGA-AB-1235';rows=[{'assay_label':a,'cd_duplicate':b},{'assay_label':b,'cd_duplicate':''}];c,q,_=duplicate_hints(rows);self.assertEqual(q,{0,1});self.assertEqual(c['flag_or_neighbour_rows'],2);self.assertEqual(ov_join(rows,{a:{},b:{}},set(),{a:1,b:0},q)[0]['FLAG_OR_NEIGHBOUR_QUARANTINE_CANDIDATE'],2)
 def test_registry_literal(self):
  g=['GSE32062.GPL6480_eset:GSM'+str(i+100) for i in range(81)];other=['OTHER_eset:S'+str(i) for i in range(211)];b=('duplicates <-\n c('+',\n'.join('"'+v+'"' for v in g+other)+')\nremove.samples <- c(tcga.lowcor.outliers, duplicates)\n').encode();tokens,entries=parse_registry(b);self.assertEqual(len(tokens),81);self.assertEqual(len(entries),292);self.assertRaises(ValueError,parse_registry,b.replace(b'OTHER_eset:S0',b'OTHER_eset:S1'))
 def test_positive(self):self.assertFalse(valid_time('nan'));self.assertFalse(valid_time('0'));self.assertTrue(valid_time('1'))

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--self-test',action='store_true');ap.add_argument('--metadata-dir',type=Path);ap.add_argument('--output',type=Path,default=Path.home()/'P6_NEW_BENCHMARK_RUNS');a=ap.parse_args()
 if a.self_test:return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful() else 1
 run(a);return 0
if __name__=='__main__':raise SystemExit(main())
