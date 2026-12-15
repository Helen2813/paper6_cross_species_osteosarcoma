#!/usr/bin/env python3
"""Evidence-only continuation after lineage R02. No model, eligibility, endpoint or orthology lock.
Patient-level inputs and outputs stay local. Public gene annotation is the only network request.
"""
import argparse, collections as C, csv, datetime as dt, gzip, hashlib, io, json, math, pathlib as P, re, shutil, statistics, subprocess, sys, tempfile, unittest, urllib.request, zipfile
PREFIX='P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE'
PARENTS={
 'lineage':('P6_ICGC_R28_LINEAGE_ANNOTATION_R02_REPAIR_20261213T164848Z_2_trglj2_review.zip','b7a90a6853356cf533807473ba48198fc67d044e1234cb71349658c282e31beb','P6_ICGC_R28_LINEAGE_ANNOTATION_RUNS'),
 'provenance':('P6_ICGC_R28_ENDPOINT_PROVENANCE_GATE_20261213T152954Z_0hi0me4f_review.zip','a6fc03984e3f6984a4e580fd78aad87da186f088280e96a25222bd3b7de0490f','P6_ICGC_R28_ENDPOINT_PROVENANCE_RUNS'),
 'qc':('P6_ICGC_R28_FULL_EXPRESSION_QC_R02_REPAIR_20261213T150755Z_gpcyp0iy_review.zip','5cacc0d4535c4f05991a4541c4a5fc64d85951ce3e7d73fe27fa2eab598c14fd','P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS')}
STUDIES={'ICGCMICRO':('PACA-AU','exp_array','EH2006',265,265),'ICGCSEQ':('PACA-AU','exp_seq','EH2005',95,69),'PCSI':('PACA-CA','exp_seq','EH2009',210,188)}
URL='https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz'
R_SOURCE=r'''
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==1L)
out <- args[[1]]
suppressPackageStartupMessages({library(ExperimentHub);library(SummarizedExperiment)})
eh <- ExperimentHub(localHub=TRUE)
hub <- query(eh,"MetaGxPancreas")
ids <- c(ICGCMICRO="EH2006",ICGCSEQ="EH2005",PCSI="EH2009")
write_tsv <- function(x,p) write.table(x,p,sep="\t",row.names=FALSE,col.names=TRUE,quote=TRUE,qmethod="double",na="",fileEncoding="UTF-8")
write_tsv(data.frame(key=c("snapshot","R","ExperimentHub","MetaGxPancreas"),value=c(as.character(snapshotDate(eh)),R.version.string,as.character(packageVersion("ExperimentHub")),as.character(packageVersion("MetaGxPancreas")))),file.path(out,"ENV.tsv"))
for (k in names(ids)) {
  id <- ids[[k]]
  stopifnot(id %in% names(hub),as.character(mcols(hub)$title[match(id,names(hub))])==paste0(k,"_SumExp"))
  o <- hub[[id]]
  stopifnot(is(o,"SummarizedExperiment"))
  cd <- as.data.frame(colData(o),stringsAsFactors=FALSE)
  labs <- colnames(o)
  stopifnot(identical(rownames(cd),labs),!anyNA(labs),!anyDuplicated(labs))
  x <- data.frame(assay_label=labs,stringsAsFactors=FALSE,check.names=FALSE)
  schema <- data.frame(field=names(cd),class=vapply(cd,function(v) paste(class(v),collapse="|"),""),exported=FALSE)
  for (i in seq_along(cd)) {
    v <- cd[[i]]
    if(is.atomic(v)&&is.null(dim(v))&&length(v)==length(labs)) {
      nm <- paste0("cd_",names(cd)[[i]])
      stopifnot(!nm %in% names(x));x[[nm]] <- as.character(v);schema$exported[[i]] <- TRUE
    }
  }
  write_tsv(x,file.path(out,paste0(k,"_clinical.tsv")))
  write_tsv(schema,file.path(out,paste0(k,"_schema.tsv")))
  # Source metadata stays local; do not export free-text clinical content in review ZIP.
  capture.output(str(metadata(o),max.level=3,give.attr=FALSE),file=file.path(out,paste0(k,"_source_metadata.txt")))
  rm(o,cd,x);invisible(gc())
}
'''
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def require(ok,msg):
 if not ok:raise ValueError(msg)
def locate(name,root):
 h=P.Path.home(); opts=sorted((h/root).glob('*/'+name))+[h/'Downloads'/name];return next((p for p in opts if p.is_file()),opts[-1])
def checked(p,h):
 require(sha(p)==h,'input hash mismatch: '+p.name)
 return p
def table(p):
 with p.open(encoding='utf-8-sig',newline='') as f:
  r=csv.DictReader(f,delimiter='\t');require(r.fieldnames and len(set(r.fieldnames))==len(r.fieldnames),'invalid TSV header');a=list(r);require(all(None not in x and None not in x.values() for x in a),'invalid row width');return a
def write_table(p,fields,rows):
 with p.open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def read_parent(p,h):
 checked(p,h)
 with zipfile.ZipFile(p) as z:
  require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'bad parent ZIP')
  return json.loads(z.read('SUMMARY.json'))
def load_catalog(p):
 with zipfile.ZipFile(p) as z:
  strata={s['stratum_id']:s for s in json.loads(z.read('FEATURE_STRATA.json')) if s['subset']=='all'}
  ids={s:set() for s in strata};seen={s:set() for s in strata}
  with z.open('FEATURE_CATALOG.tsv.gz') as f,gzip.GzipFile(fileobj=f) as gz,io.TextIOWrapper(gz,encoding='utf-8') as t:
   for r in csv.DictReader(t,delimiter='\t'):
    s=r['stratum_id'];x=r['literal_feature_id']
    if s not in strata:continue
    require(x not in seen[s] and int(r['groups_total'])==strata[s]['groups'],'catalog duplicate/count');seen[s].add(x)
    if int(r['groups_unique_valid_normalized'])==int(r['groups_total']):ids[s].add(x)
  for s,v in ids.items():require(len(v)==strata[s]['unique_valid_normalized_intersection'],'catalog intersection mismatch')
  array=[s for s in strata if strata[s]['type']=='exp_array'];rna=[s for s in strata if strata[s]['type']=='exp_seq']
  require(len(array)==1 and len(rna)==5 and len(ids[array[0]])==47265,'unexpected strata')
  common=set.intersection(*(ids[s] for s in rna));require(len(common)==47358,'unexpected RNA intersection')
  return strata,ids,array[0],common
def num(x):
 try:
  y=float(x);return y if math.isfinite(y) else None
 except (ValueError,TypeError):return None
def valid_pos(x):
 y=num(x);return y if y is not None and y>0 else None
def time_summary(pairs):
 # Fixed alternative scales are descriptive. Do not infer a unit from fit or choose an endpoint.
 out={}
 for label,factor in [('days',1.),('months_365.25_over_12',365.25/12),('years_365.25',365.25)]:
  dif=[abs(x*factor-y) for x,y in pairs]
  out[label]={'n':len(dif),'within_1_day':sum(x<=1 for x in dif),'within_30.4375_days':sum(x<=365.25/12 for x in dif),'median_absolute_days':statistics.median(dif) if dif else None}
 return out
def normalized(k):return re.sub('[^a-z0-9]','',k.removeprefix('cd_').lower())
def role(k):
 n=normalized(k)
 if n in {'age','ageatdiagnosis','diagnosisage','ageatdiagnoses','ageatdiagnosisyears','patientage','ageyears'}:return 'age'
 if n in {'os','overallsurvival','survival','osstatus','osevent','vitalstatus','event','death','survivalstatus','overallsurvivalstatus','status','censor','censored','censoring','osindicator'}:return 'status_candidate'
 if n in {'time','ostime','osdays','osmonths','osyears','survivaltime','survivaldays','survivalmonths','overallsurvivaltime','overallsurvivaldays','overallsurvivalmonths','overallsurvivalyears','timetodeath','followuptime','daystodeath','daystolastfollowup'}:return 'time_candidate'
 if ('survival' in n or n.startswith('os')) and any(x in n for x in ('time','day','month','year','duration')):return 'time_candidate'
 if ('survival' in n or n.startswith('os')) and any(x in n for x in ('status','event','censor','death')):return 'status_candidate'
 return None
def status_token(x):
 x=x.strip().lower()
 return x if x in {'0','1','0.0','1.0','true','false','alive','dead','deceased','living','censored','uncensored','yes','no','event','death','0:living','1:deceased','0:alive','1:dead'} else ('missing' if x in {'','na','nan','n/a','null','unknown'} else 'other_literal')
def donor_rows(rr,project):
 d=C.defaultdict(list)
 for r in rr:
  if r['project']==project and r['submitted_donor']:d[r['submitted_donor']].append(r)
 return d
def identity_evidence(rr,study,old,clinical,out=None,expected=None):
 project,typ,hub,n,matched=STUDIES[study];n,matched=expected or (n,matched)
 labels=[r['sample_id'] for r in old];cl={r['assay_label']:r for r in clinical}
 require(len(labels)==n and len(set(labels))==n and len(cl)==len(clinical)==n and set(labels)==set(cl),'cached sample labels changed')
 idx=donor_rows(rr,project);counts=C.Counter();pairs=[];local=[]
 for lab in labels:
  records=idx.get(lab,[]);ds={r['donor'] for r in records};right=[r for r in records if r['type']==typ]
  if not records:counts['no_expression_donor_match']+=1;continue
  if len(ds)!=1:counts['ambiguous_donor']+=1;continue
  counts['unique_project_donor_match']+=1
  counts['matching_platform']+=bool(right);counts['other_platform_only']+=not bool(right)
  # Consistency across all profiles of that donor, not arbitrary selection.
  vals={tuple(r[k] for k in ['vital_status','survival_raw','followup_raw','age_raw','endpoint_flag']) for r in records}
  require(len(vals)==1,'clinical values inconsistent across profiles')
  vital,surv,follow,age,flag=next(iter(vals));vital=vital.strip().lower()
  counts['matched_platform_profiles']+=len(right);counts['multiple_matching_platform_profiles']+=len(right)>1
  counts['matched_with_primary_profile']+=any(r['primary_label'] for r in right)
  # Compare only same-platform matches. No best-fit resolution of conflicting endpoints.
  if right:
   pairs.append((cl[lab],vital,surv,follow,age,flag));local.append({'sample_label':lab,'donor':next(iter(ds)),'same_platform_profiles':len(right),'endpoint_flag':flag})
 require(counts['matching_platform']==matched,'prior literal match count changed')
 if out:write_table(out,['sample_label','donor','same_platform_profiles','endpoint_flag'],local)
 fields=[k for k in clinical[0] if role(k)] if clinical else []
 reports=[]
 for k in fields:
  r=role(k);result={'field':k,'role_candidate':r}
  if r=='status_candidate':
   result['cross_tab']=[{'icgc_vital_status':v if v in {'alive','deceased'} else 'other','metagx_value':m,'n':n} for (v,m),n in sorted(C.Counter((v,status_token(c[k])) for c,v,*_ in pairs).items())]
  elif r=='time_candidate':
   for label,filter_conflict in [('all_positive_candidate_times',False),('without_flagged_conflicts',True)]:
    pp=[]
    for c,v,s,f,a,flag in pairs:
     if filter_conflict and flag not in {'alive_positive','death_positive'}:continue
     x=valid_pos(c[k]);y=valid_pos(s if v=='deceased' else f if v=='alive' else '')
     if x is not None and y is not None:pp.append((x,y))
    result[label]=time_summary(pp)
  else:
   dif=[abs(num(c[k])-num(a)) for c,v,s,f,a,flag in pairs if num(c[k]) is not None and num(a) is not None]
   result.update(n=len(dif),within_one_year=sum(x<=1 for x in dif),median_abs_difference=statistics.median(dif) if dif else None)
  reports.append(result)
 return {'study':study,'records':len(labels),'counts':dict(counts),'same_platform_endpoint_flags':dict(C.Counter(p[-1] for p in pairs)),'candidate_fields':reports,'all_exported_column_names':list(clinical[0]) if clinical else [],'warning':'exact donor-label evidence; time scales and status coding NOT adjudicated; no sample identity or independence lock'}
def gene_info(p):
 genes={};reverse=C.defaultdict(set)
 with gzip.open(p,'rt',encoding='utf-8',newline='') as f:
  r=csv.DictReader(f,delimiter='\t');require({'#tax_id','GeneID','Symbol','dbXrefs','type_of_gene'}<=set(r.fieldnames or []),'bad gene_info header')
  for x in r:
   require(x['#tax_id']=='9606' and re.fullmatch('[1-9][0-9]*',x['GeneID'] or '') and x['GeneID'] not in genes,'wrong taxon/duplicate GeneID')
   ens={s.split(':',1)[1] for s in x['dbXrefs'].split('|') if re.fullmatch(r'Ensembl:ENSG\d{11}',s)}
   g=x['GeneID'];genes[g]=(x['Symbol'],x['type_of_gene'],ens)
   for e in ens:reverse[e].add(g)
 require(bool(genes),'empty gene_info');return genes,reverse
def mapping(probes,strict_ids,genes,rev):
 rows=[];counts=C.Counter();eligible=C.Counter()
 for r in probes:
  g=r['entrez_literal'];e='';typ='';symbol=''
  if r['status']!='single_numeric_entrez':status='no_single_historical_entrez'
  elif g not in genes:status='not_in_current_human_gene_info'
  else:
   symbol,typ,ens=genes[g]
   if len(ens)==0:status='no_current_ensembl_xref'
   elif len(ens)!=1:status='multiple_current_ensembl_xrefs'
   else:
    e=next(iter(ens))
    if rev[e]!={g}:status='nonreciprocal_unique_xref'
    elif e not in strict_ids:status='outside_strict_all_rna_intersection'
    else:status='candidate_reciprocal_xref_in_strict_rna';eligible[e]+=1
  counts[status]+=1;rows.append({'probe_id':r['probe_id'],'historical_entrez':g,'current_symbol':symbol,'current_gene_type':typ,'ensembl_candidate':e,'status':status})
 return rows,{'probe_status_counts':dict(counts),'unique_candidate_ensembl_genes':len(eligible),'candidate_genes_with_multiple_probes':sum(x>1 for x in eligible.values()),'strict_rna_ids':len(strict_ids),'rna_ids_with_reciprocal_current_xref':sum(len(rev.get(e,set()))==1 and len(genes[next(iter(rev[e]))][2])==1 for e in strict_ids),'scope':'NCBI current dbXrefs evidence only; no historical Ensembl version, probe specificity, gene history, probe collapse or orthology lock'}
def fetch(p):
 req=urllib.request.Request(URL,headers={'User-Agent':'P6-research-source-audit/1.0'})
 h=hashlib.sha256();n=0;tmp=p.with_suffix('.partial')
 try:
  with urllib.request.urlopen(req,timeout=90) as r,tmp.open('xb') as f:
   for b in iter(lambda:r.read(1024*1024),b''):
    n+=len(b);require(n<=100*1024*1024,'gene_info size cap');h.update(b);f.write(b)
   cl=r.headers.get('Content-Length');require(n>0 and (not cl or n==int(cl)),'download incomplete')
   meta={'source_url':URL,'retrieved_url':r.geturl(),'bytes':n,'sha256':h.hexdigest(),'last_modified':r.headers.get('Last-Modified',''),'etag':r.headers.get('ETag',''),'retrieved_utc':dt.datetime.now(dt.timezone.utc).isoformat()}
  tmp.rename(p);return meta
 finally:
  if tmp.exists():tmp.unlink()
def run(a):
 a.output.mkdir(parents=True,exist_ok=True);dest=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output));print('RUN_DIR:',dest,flush=True)
 report={'status':'HOLD','endpoint_lock':'HOLD','identity_lock':'HOLD','feature_lock':'HOLD','no_modeling':True,'steps':{},'parent_sha256':{k:v[1] for k,v in PARENTS.items()},'script_sha256':sha(P.Path(__file__))};err=[]
 def step(name,fn):
  try:
   res=fn();dump(dest/(name+'.json'),res);report['steps'][name]='PASS_EVIDENCE';print(name,'PASS_EVIDENCE',flush=True);return res
  except Exception as e:
   report['steps'][name]='HOLD';err.append({'step':name,'type':type(e).__name__,'reason':'See LOCAL_ERRORS.txt for details'});print(name,'HOLD',type(e).__name__,flush=True)
   with (dest/'LOCAL_ERRORS.txt').open('a',encoding='utf-8') as f:f.write(name+': '+repr(e)+'\n')
   return None
 try:
  for k,(_,h,_) in PARENTS.items():read_parent(getattr(a,k),h)
  with zipfile.ZipFile(a.lineage) as z:
   prev=json.loads(z.read('SUMMARY.json'));gpl=json.loads(z.read('GPL10558_ANNOTATION.json'));met=json.loads(z.read('METAGX_CACHE_EXPORT.json'))
  require(prev['status']=='PASS_RECOVERY_EVIDENCE_HOLD_SCIENTIFIC_LOCKS','lineage not passed');report['steps']['PARENTS']='PASS'
  base=a.lineage.parent;profile=a.profiles or a.provenance.parent/'LOCAL_PROFILE_EVIDENCE.json'
  def identity():
   rr=json.loads(checked(profile,prev['local_profiles_sha256']).read_bytes());require(len(rr)==736,'profile count changed')
   mdir=a.metagx or base/'LOCAL_METAGX';old={x['name']:x['sha256'] for x in met['metadata_files']}
   previous={k:table(checked(mdir/(k+'.tsv'),old[k+'.tsv'])) for k in STUDIES}
   rd=dest/'LOCAL_CLINICAL';rd.mkdir();rs=dest/'EXPORT_CACHED_CLINICAL.R';rs.write_text(R_SOURCE,encoding='utf-8')
   exe=a.rscript or shutil.which('Rscript');require(exe is not None,'Rscript missing')
   with (rd/'R.log').open('x') as f:cp=subprocess.run([str(exe),'--vanilla',str(rs),str(rd)],stdout=f,stderr=subprocess.STDOUT,check=False)
   require(cp.returncode==0,'R cache export failed; see LOCAL_CLINICAL/R.log')
   env={r['key']:r['value'] for r in table(rd/'ENV.tsv')};oldenv={r['key']:r['value'] for r in met['environment']};require(env['snapshot']==oldenv['hub_snapshot'] and env['R']==oldenv['R_version'] and env['ExperimentHub']==oldenv['ExperimentHub_version'] and env['MetaGxPancreas']==oldenv['MetaGxPancreas_version'],'R cache environment changed')
   results=[]
   for k in STUDIES:
    p=rd/(k+'_clinical.tsv');x=identity_evidence(rr,k,previous[k],table(p),rd/(k+'_links.tsv'));x['clinical_export_sha256']=sha(p);x['schema']=table(rd/(k+'_schema.tsv'));results.append(x)
   return {'environment':env,'studies':results,'status':'PASS_CLINICAL_COMPARISON_EVIDENCE_HOLD_IDENTITY_AND_ENDPOINT'}
  step('IDENTITY_ENDPOINT_EVIDENCE',identity)
  def features():
   strata,ids,arr,common=load_catalog(a.qc);p=a.probe_map or base/'LOCAL_GPL10558_PROBE_MAP.tsv';probes=table(checked(p,gpl['local_map_sha256']))
   require(len(probes)==len({r['probe_id'] for r in probes})==47265 and {r['probe_id'] for r in probes}==ids[arr],'probe set mismatch');require(dict(C.Counter(r['status'] for r in probes))==gpl['status_counts'],'probe status mismatch')
   f=a.gene_info or dest/'Homo_sapiens.gene_info.gz'
   if a.gene_info:meta={'mode':'provided_local_file','sha256':sha(f),'bytes':f.stat().st_size}
   else:
    require(not a.offline,'offline: provide --gene-info');meta=fetch(f)
   genes,rev=gene_info(f);rows,summary=mapping(probes,common,genes,rev);summary.update(source=meta,current_human_gene_records=len(genes),rna_strata={s:len(ids[s]) for s in strata if s!=arr})
   write_table(dest/'LOCAL_PROBE_GENE_BRIDGE.tsv',list(rows[0]),rows);summary['bridge_sha256']=sha(dest/'LOCAL_PROBE_GENE_BRIDGE.tsv');return summary
  step('CURRENT_HUMAN_GENE_BRIDGE',features)
  report['status']='PASS_EVIDENCE_HOLD_SCIENTIFIC_LOCKS' if not err else 'PARTIAL_EVIDENCE_HOLD_SCIENTIFIC_LOCKS'
 except Exception as e:
  report['steps']['PARENTS']='HOLD';err.append({'step':'PARENTS','type':type(e).__name__,'reason':'See LOCAL_ERRORS.txt'});(dest/'LOCAL_ERRORS.txt').write_text(repr(e)+'\n')
 report['errors']=len(err);dump(dest/'SUMMARY.json',report);dump(dest/'ERRORS.json',err);(dest/'SCRIPT.py').write_bytes(P.Path(__file__).read_bytes())
 zp=dest/(dest.name+'_review.zip')
 with zipfile.ZipFile(zp,'x',compression=zipfile.ZIP_DEFLATED) as z:
  for n in ['SUMMARY.json','ERRORS.json','IDENTITY_ENDPOINT_EVIDENCE.json','CURRENT_HUMAN_GENE_BRIDGE.json','EXPORT_CACHED_CLINICAL.R','SCRIPT.py']:
   if (dest/n).exists():z.write(dest/n,n)
 print('REVIEW_ZIP:',zp,flush=True);print('STATUS:',report['status'],flush=True);return 0 if not err else 2
class Tests(unittest.TestCase):
 def test_time(self):self.assertEqual(time_summary([(12,365.25)])['months_365.25_over_12']['within_1_day'],1)
 def test_role(self):self.assertEqual(role('cd_overall_survival_time'),'time_candidate');self.assertEqual(role('cd_os_status'),'status_candidate');self.assertIsNone(role('cd_PFS'))
 def test_gene(self):
  with tempfile.TemporaryDirectory() as d:
   p=P.Path(d)/'g.gz'
   with gzip.open(p,'wt') as f:f.write('#tax_id\tGeneID\tSymbol\tdbXrefs\ttype_of_gene\n9606\t1\tA\tEnsembl:ENSG00000000001\tprotein-coding\n9606\t2\tB\tEnsembl:ENSG00000000002\tprotein-coding\n9606\t3\tC\tEnsembl:ENSG00000000002\tother\n')
   g,r=gene_info(p);rows,s=mapping([{'probe_id':str(i),'entrez_literal':str(i),'status':'single_numeric_entrez'} for i in range(1,5)],{'ENSG00000000001','ENSG00000000002'},g,r);self.assertEqual(s['unique_candidate_ensembl_genes'],1);self.assertEqual(s['probe_status_counts']['nonreciprocal_unique_xref'],2);self.assertEqual(s['probe_status_counts']['not_in_current_human_gene_info'],1)
 def test_wrong_taxon(self):
  with tempfile.TemporaryDirectory() as d:
   p=P.Path(d)/'g.gz'
   with gzip.open(p,'wt') as f:f.write('#tax_id\tGeneID\tSymbol\tdbXrefs\ttype_of_gene\n10090\t1\tA\t-\tother\n')
   self.assertRaises(ValueError,gene_info,p)
 def test_identity(self):
  x=dict(project='PACA-AU',submitted_donor='X',donor='D',type='exp_array',vital_status='deceased',survival_raw='365.25',followup_raw='',age_raw='50',endpoint_flag='death_positive',primary_label=True)
  old=[{'sample_id':'X'},{'sample_id':'Y'}];cl=[{'assay_label':'X','cd_os_time':'12','cd_os_status':'1'},{'assay_label':'Y','cd_os_time':'1','cd_os_status':'0'}];s=identity_evidence([x,x], 'ICGCMICRO',old,cl,expected=(2,1));self.assertEqual(s['counts']['matching_platform'],1);self.assertEqual(s['counts']['multiple_matching_platform_profiles'],1);self.assertEqual(s['candidate_fields'][0]['without_flagged_conflicts']['months_365.25_over_12']['within_1_day'],1);self.assertNotIn('"X"',json.dumps(s))
  self.assertRaises(ValueError,identity_evidence,[x],'ICGCMICRO',old,[cl[0],cl[0]],None,(2,1))
 def test_conflict(self):
  x=dict(project='PACA-AU',submitted_donor='X',donor='D',type='exp_array',vital_status='deceased',survival_raw='5',followup_raw='9',age_raw='50',endpoint_flag='death_positive_followup_after_death',primary_label=True)
  s=identity_evidence([x],'ICGCMICRO',[{'sample_id':'X'}],[{'assay_label':'X','cd_os_time':'5'}],expected=(1,1));self.assertEqual(s['candidate_fields'][0]['without_flagged_conflicts']['days']['n'],0)
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k,(name,h,root) in PARENTS.items():p.add_argument('--'+k,type=P.Path,default=locate(name,root))
 for k in ('profiles','metagx','probe-map','gene-info'):p.add_argument('--'+k,type=P.Path)
 p.add_argument('--rscript');p.add_argument('--offline',action='store_true');p.add_argument('--output',type=P.Path,default=P.Path.home()/'P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE_RUNS');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
  if not r.wasSuccessful():return 2
  if all(getattr(a,k).is_file() for k in PARENTS):
   for k,(_,h,_) in PARENTS.items():read_parent(getattr(a,k),h)
   s,ids,arr,common=load_catalog(a.qc);print('PARENT_CHECK PASS; PROBES',len(ids[arr]),'RNA_INTERSECTION',len(common))
  else:print('Parent check not run: exact archives not found')
  print('R and live NCBI not exercised by self-test');return 0
 return run(a)
if __name__=='__main__':sys.exit(main())
