#!/usr/bin/env python3
"""R02: repair human gene-ID bridge only; preserve R01 clinical evidence; no model or scientific locks."""
import argparse, collections as C, csv, datetime as dt, gzip, hashlib, io, json, math, pathlib as P, re, shutil, statistics, subprocess, sys, tempfile, unittest, urllib.request, urllib.error, zipfile, time
PREFIX='P6_ICGC_R28_GENE_BRIDGE_R02_REPAIR'
PARENTS={
 'lineage':('P6_ICGC_R28_LINEAGE_ANNOTATION_R02_REPAIR_20261213T164848Z_2_trglj2_review.zip','b7a90a6853356cf533807473ba48198fc67d044e1234cb71349658c282e31beb','P6_ICGC_R28_LINEAGE_ANNOTATION_RUNS'),
 'provenance':('P6_ICGC_R28_ENDPOINT_PROVENANCE_GATE_20261213T152954Z_0hi0me4f_review.zip','a6fc03984e3f6984a4e580fd78aad87da186f088280e96a25222bd3b7de0490f','P6_ICGC_R28_ENDPOINT_PROVENANCE_RUNS'),
 'qc':('P6_ICGC_R28_FULL_EXPRESSION_QC_R02_REPAIR_20261213T150755Z_gpcyp0iy_review.zip','5cacc0d4535c4f05991a4541c4a5fc64d85951ce3e7d73fe27fa2eab598c14fd','P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS')}
STUDIES={'ICGCMICRO':('PACA-AU','exp_array','EH2006',265,265),'ICGCSEQ':('PACA-AU','exp_seq','EH2005',95,69),'PCSI':('PACA-CA','exp_seq','EH2009',210,188)}
URL='https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz'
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

# R01 evidence and code are immutable inputs. No R, outcomes or expression processing.
PRIOR=('P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE_20261213T170319Z_5re7tzm8_review.zip','a57c1a2f3b5b161835767090c1425b9c2372cd949cd09140364e0f824cb30794','P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE_RUNS')
PRIOR_SCRIPT_SHA='5545183faaaf71b29d775f33d5cd4cec4773e55b6f3cc96e92d0111fad201fb8'
class GateError(ValueError):
 def __init__(self,code,**details):
  super().__init__(code);self.code=code;self.details=details

def gate(ok,code,**details):
 if not ok:raise GateError(code,**details)

def old_diagnosis(p):
 if not p.is_file():return {'status':'LOCAL_ERROR_LOG_NOT_FOUND'}
 # Do not copy free text, local paths or arbitrary exception messages into review.
 text=p.read_text(encoding='utf-8',errors='replace')[:65536]
 codes={'bad gene_info header':'BAD_GENE_INFO_HEADER','wrong taxon/duplicate GeneID':'WRONG_TAXON_OR_DUPLICATE_ID','empty gene_info':'EMPTY_GENE_INFO','probe set mismatch':'PROBE_SET_MISMATCH','probe status mismatch':'PROBE_STATUS_MISMATCH','invalid TSV header':'INVALID_TSV_HEADER','invalid row width':'INVALID_TSV_ROW_WIDTH','gene_info size cap':'SOURCE_SIZE_CAP','download incomplete':'DOWNLOAD_INCOMPLETE','input hash mismatch: LOCAL_GPL10558_PROBE_MAP.tsv':'PROBE_MAP_HASH_MISMATCH','catalog duplicate/count':'CATALOG_DUPLICATE_OR_COUNT','catalog intersection mismatch':'CATALOG_INTERSECTION_MISMATCH','unexpected RNA intersection':'RNA_INTERSECTION_MISMATCH','unexpected strata':'STRATUM_MISMATCH','offline: provide --gene-info':'OFFLINE_NO_SOURCE'}
 found=sorted({v for k,v in codes.items() if k in text})
 return {'status':'RECOGNIZED_R01_ERROR' if found else 'UNCLASSIFIED_R01_ERROR_SEE_LOCAL_LOG','codes':found,'log_sha256':sha(p)}

def raw_gene_info(p):
 # NCBI distributes literal tab-separated records, not a quoted CSV dialect.
 # Preserve every field exactly. Never drop another taxon or a duplicate ID.
 genes={};reverse=C.defaultdict(set);lines=0;taxa=C.Counter()
 with gzip.open(p,'rt',encoding='utf-8-sig',newline='') as f:
  head=f.readline().rstrip('\r\n').split('\t')
  needed={'#tax_id','GeneID','Symbol','dbXrefs','type_of_gene'}
  gate(needed<=set(head) and len(set(head))==len(head),'BAD_GENE_INFO_HEADER',columns=len(head))
  ix={k:head.index(k) for k in needed}
  for ln,line in enumerate(f,2):
   a=line.rstrip('\r\n').split('\t');lines+=1
   gate(len(a)==len(head),'GENE_INFO_ROW_WIDTH',line=ln,expected=len(head),observed=len(a))
   tax=a[ix['#tax_id']];taxa[tax if re.fullmatch('[0-9]+',tax) else 'non_numeric']+=1
   gate(tax=='9606','UNEXPECTED_TAXON',line=ln,taxon=tax if re.fullmatch('[0-9]+',tax) else 'non_numeric')
   g=a[ix['GeneID']];gate(bool(re.fullmatch('[1-9][0-9]*',g)),'BAD_GENE_ID',line=ln)
   gate(g not in genes,'DUPLICATE_GENE_ID',line=ln)
   ens={v.split(':',1)[1] for v in a[ix['dbXrefs']].split('|') if re.fullmatch(r'Ensembl:ENSG\d{11}',v)}
   genes[g]=(a[ix['Symbol']],a[ix['type_of_gene']],ens)
   for e in ens:reverse[e].add(g)
 gate(bool(genes),'EMPTY_GENE_INFO')
 return genes,reverse,{'rows':lines,'taxonomy_counts':dict(taxa),'header':head}

def source_fetch(p):
 # Only the exact public human gene_info URL is downloaded. Atomic destination.
 req=urllib.request.Request(URL,headers={'User-Agent':'P6-research-source-audit/2.0','Accept-Encoding':'identity'})
 tmp=p.with_suffix('.partial');n=0;h=hashlib.sha256()
 try:
  with urllib.request.urlopen(req,timeout=90) as r,tmp.open('xb') as f:
   for b in iter(lambda:r.read(1024*1024),b''):
    n+=len(b);gate(n<=100*1024*1024,'SOURCE_SIZE_CAP');f.write(b);h.update(b)
   cl=r.headers.get('Content-Length');gate(n>0 and (not cl or n==int(cl)),'DOWNLOAD_INCOMPLETE')
   meta={'mode':'fresh_official_download','source_url':URL,'retrieved_url':r.geturl(),'bytes':n,'sha256':h.hexdigest(),'last_modified':r.headers.get('Last-Modified',''),'etag':r.headers.get('ETag',''),'retrieved_utc':dt.datetime.now(dt.timezone.utc).isoformat()}
  tmp.rename(p);return meta
 finally:
  if tmp.exists():tmp.unlink()

def diagnosis(e,stage):
 x={'stage':stage,'exception_type':type(e).__name__}
 if isinstance(e,GateError):x.update(code=e.code,details=e.details)
 elif isinstance(e,urllib.error.HTTPError):x.update(code='HTTP_ERROR',http_status=e.code)
 elif isinstance(e,urllib.error.URLError):x.update(code='NETWORK_ERROR')
 elif isinstance(e,(gzip.BadGzipFile,EOFError)):x.update(code='GZIP_INVALID_OR_TRUNCATED')
 elif isinstance(e,UnicodeError):x.update(code='ENCODING_ERROR')
 elif isinstance(e,FileNotFoundError):x.update(code='LOCAL_INPUT_MISSING')
 elif isinstance(e,PermissionError):x.update(code='LOCAL_PERMISSION_ERROR')
 else:
  safe={'bad parent ZIP','catalog duplicate/count','catalog intersection mismatch','unexpected strata','unexpected RNA intersection','invalid TSV header','invalid row width'}
  x.update(code=str(e).upper().replace(' ','_').replace('/','_') if str(e) in safe else 'UNCLASSIFIED_SEE_LOCAL_ERRORS')
 return x

def previous_dir(archive,root):
 # A copy in Downloads is not the directory of the original run.
 expected=P.Path.home()/root/archive.name.removesuffix('_review.zip')
 if expected.is_dir():return expected
 return archive.parent

def bind(a):
 for k,(_,h,_) in PARENTS.items():read_parent(getattr(a,k),h)
 prior=read_parent(a.prior,PRIOR[1]);gate(prior['script_sha256']==PRIOR_SCRIPT_SHA,'R01_SCRIPT_HASH_MISMATCH')
 gate(prior['status']=='PARTIAL_EVIDENCE_HOLD_SCIENTIFIC_LOCKS' and prior['steps']['IDENTITY_ENDPOINT_EVIDENCE']=='PASS_EVIDENCE' and prior['steps']['CURRENT_HUMAN_GENE_BRIDGE']=='HOLD','UNEXPECTED_R01_STATUS')
 gate(prior['parent_sha256']=={k:v[1] for k,v in PARENTS.items()},'R01_PARENT_BINDING_MISMATCH')
 with zipfile.ZipFile(a.prior) as z:
  gate(hashlib.sha256(z.read('SCRIPT.py')).hexdigest()==PRIOR_SCRIPT_SHA,'R01_SCRIPT_HASH_MISMATCH')
  clinical=z.read('IDENTITY_ENDPOINT_EVIDENCE.json');ce=json.loads(clinical)
  gate(ce['status']=='PASS_CLINICAL_COMPARISON_EVIDENCE_HOLD_IDENTITY_AND_ENDPOINT','UNEXPECTED_CLINICAL_STATUS')
  gate({r['study']:r['counts']['matching_platform'] for r in ce['studies']}=={'ICGCMICRO':265,'ICGCSEQ':69,'PCSI':188},'UNEXPECTED_CLINICAL_COUNTS')
 with zipfile.ZipFile(a.lineage) as z:gpl=json.loads(z.read('GPL10558_ANNOTATION.json'))
 return clinical,gpl

def map_inputs(a,gpl):
 strata,ids,arr,common=load_catalog(a.qc)
 p=a.probe_map or previous_dir(a.lineage,PARENTS['lineage'][2])/'LOCAL_GPL10558_PROBE_MAP.tsv'
 gate(sha(p)==gpl['local_map_sha256'],'PROBE_MAP_HASH_MISMATCH')
 probes=table(p)
 gate(len(probes)==len({r['probe_id'] for r in probes})==47265 and {r['probe_id'] for r in probes}==ids[arr],'PROBE_SET_MISMATCH')
 gate(dict(C.Counter(r['status'] for r in probes))==gpl['status_counts'],'PROBE_STATUS_MISMATCH')
 return probes,common,strata,ids,arr

def source_and_parse(a,dest,old):
 prior_cache=old/'Homo_sapiens.gene_info.gz';attempts=[]
 def inspect(p,meta):
  try:
   genes,rev,info=raw_gene_info(p)
   attempts.append({'status':'PASS','source':meta,'validation':info});dump(dest/'SOURCE_ATTEMPTS.json',attempts)
   return genes,rev,info,meta
  except Exception as e:
   attempts.append({'status':'HOLD','source':meta,'diagnostic':diagnosis(e,'GENE_INFO_PARSE')});dump(dest/'SOURCE_ATTEMPTS.json',attempts);raise
 if a.gene_info:
  p=a.gene_info;return inspect(p,{'mode':'user_provided_unverified_origin','sha256':sha(p),'bytes':p.stat().st_size})
 if prior_cache.is_file() and not a.refresh:
  meta={'mode':'R01_local_cache','sha256':sha(prior_cache),'bytes':prior_cache.stat().st_size,'source_url_expected':URL,'warning':'R01 did not persist the HTTP receipt before failing; URL is expected, not independently verified.'}
  try:
   genes,rev,info,meta=inspect(prior_cache,meta)
   # The old file cannot be byte-bound to a saved download receipt. Capture a fresh
   # official snapshot by default; offline cache evidence remains explicitly unverified.
   if a.offline:return genes,rev,info,meta
  except Exception:
   if a.offline:raise
 gate(not a.offline,'OFFLINE_NO_USABLE_SOURCE')
 p=dest/'Homo_sapiens.gene_info.gz'
 try:meta=source_fetch(p)
 except Exception as e:
  attempts.append({'status':'HOLD','diagnostic':diagnosis(e,'NCBI_DOWNLOAD')});dump(dest/'SOURCE_ATTEMPTS.json',attempts);raise
 dump(dest/'SOURCE_RECEIPT.json',meta)
 return inspect(p,meta)

def run(a):
 a.output.mkdir(parents=True,exist_ok=True);dest=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output));print('RUN_DIR:',dest,flush=True)
 report={'status':'HOLD','identity_lock':'HOLD','endpoint_lock':'HOLD','feature_lock':'HOLD','no_modeling':True,'steps':{},'script_sha256':sha(P.Path(__file__)),'parent_sha256':dict({k:v[1] for k,v in PARENTS.items()},identity_r01=PRIOR[1])};errors=[];stage='PARENT_BINDING'
 try:
  clinical,gpl=bind(a);(dest/'IDENTITY_ENDPOINT_EVIDENCE.json').write_bytes(clinical);report['clinical_evidence_sha256']=hashlib.sha256(clinical).hexdigest();report['steps'][stage]='PASS';report['steps']['CLINICAL_EVIDENCE']='PRESERVED_BYTE_IDENTICAL'
  old=a.prior_run or previous_dir(a.prior,PRIOR[2]);dump(dest/'R01_DIAGNOSTIC.json',old_diagnosis(old/'LOCAL_ERRORS.txt'))
  stage='PROBE_AND_RNA_CATALOG';probes,common,strata,ids,arr=map_inputs(a,gpl);report['steps'][stage]='PASS'
  stage='GENE_INFO_SOURCE';genes,rev,info,meta=source_and_parse(a,dest,old);report['steps'][stage]='PASS_EVIDENCE'
  stage='RECIPROCAL_XREF_MAPPING';rows,summary=mapping(probes,common,genes,rev)
  gate(sum(summary['probe_status_counts'].values())==47265,'PROBE_MAPPING_COUNT_MISMATCH')
  # Public annotation only: export entire mapping for independent review.
  pp=dest/'PROBE_GENE_BRIDGE.tsv';write_table(pp,list(rows[0]),rows)
  rn=[]
  for e in sorted(common):
   matches=rev.get(e,set());g='';st='no_current_entrez_xref'
   if len(matches)>1:st='multiple_current_entrez_xrefs'
   elif len(matches)==1:
    g=next(iter(matches));st='reciprocal_unique' if len(genes[g][2])==1 else 'nonreciprocal_unique_xref'
   rn.append({'ensembl_literal':e,'entrez_candidate':g,'gene_type':genes[g][1] if g else '', 'status':st})
  rp=dest/'RNA_GENE_BRIDGE.tsv';write_table(rp,list(rn[0]),rn)
  rc=dict(C.Counter(r['status'] for r in rn));gate(rc.get('reciprocal_unique',0)==summary['rna_ids_with_reciprocal_current_xref'],'RNA_MAPPING_COUNT_MISMATCH')
  summary.update(source=meta,source_validation=info,current_human_gene_records=len(genes),rna_strata={s:len(ids[s]) for s in strata if s!=arr},rna_status_counts=rc,probe_bridge_sha256=sha(pp),rna_bridge_sha256=sha(rp))
  dump(dest/'CURRENT_HUMAN_GENE_BRIDGE.json',summary);report['steps'][stage]='PASS_EVIDENCE'
  report['status']='PASS_RECOVERY_EVIDENCE_HOLD_SCIENTIFIC_LOCKS' if meta['mode']=='fresh_official_download' else 'PASS_MAPPING_EVIDENCE_HOLD_SOURCE_RECEIPT_AND_SCIENTIFIC_LOCKS'
 except Exception as e:
  report['steps'][stage]='HOLD';errors.append(diagnosis(e,stage));(dest/'LOCAL_ERRORS.txt').write_text(repr(e)+'\n',encoding='utf-8')
 report['errors']=len(errors);dump(dest/'SUMMARY.json',report);dump(dest/'ERRORS.json',errors);(dest/'SCRIPT.py').write_bytes(P.Path(__file__).read_bytes())
 zp=dest/(dest.name+'_review.zip')
 allowed=['SUMMARY.json','ERRORS.json','R01_DIAGNOSTIC.json','SOURCE_ATTEMPTS.json','SOURCE_RECEIPT.json','IDENTITY_ENDPOINT_EVIDENCE.json','CURRENT_HUMAN_GENE_BRIDGE.json','PROBE_GENE_BRIDGE.tsv','RNA_GENE_BRIDGE.tsv','SCRIPT.py']
 with zipfile.ZipFile(zp,'x',compression=zipfile.ZIP_DEFLATED) as z:
  for n in allowed:
   if (dest/n).is_file():z.write(dest/n,n)
 print('REVIEW_ZIP:',zp,flush=True);print('STATUS:',report['status'],flush=True);return 2 if errors else 0

class Tests(unittest.TestCase):
 def fixture(self,rows,head='#tax_id\tGeneID\tSymbol\tdbXrefs\ttype_of_gene'):
  d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup);p=P.Path(d.name)/'g.gz'
  with gzip.open(p,'wt',encoding='utf-8') as f:f.write(head+'\n'+'\n'.join(rows)+'\n')
  return p
 def test_literal_quotes(self):
  g,r,info=raw_gene_info(self.fixture(['9606\t1\t"quoted\tEnsembl:ENSG00000000001\tprotein-coding','9606\t2\tB\t-\tother']));self.assertEqual(len(g),2);self.assertEqual(g['1'][0],'"quoted');self.assertEqual(info['rows'],2)
 def test_header(self):
  with self.assertRaisesRegex(GateError,'BAD_GENE_INFO_HEADER'):raw_gene_info(self.fixture(['x'],'foo'))
 def test_row_width(self):
  with self.assertRaisesRegex(GateError,'GENE_INFO_ROW_WIDTH'):raw_gene_info(self.fixture(['9606\t1\tA\t-']))
 def test_taxon(self):
  with self.assertRaisesRegex(GateError,'UNEXPECTED_TAXON'):raw_gene_info(self.fixture(['10090\t1\tA\t-\tother']))
 def test_duplicate(self):
  with self.assertRaisesRegex(GateError,'DUPLICATE_GENE_ID'):raw_gene_info(self.fixture(['9606\t1\tA\t-\tother']*2))
 def test_bad_id(self):
  with self.assertRaisesRegex(GateError,'BAD_GENE_ID'):raw_gene_info(self.fixture(['9606\t0\tA\t-\tother']))
 def test_mapping(self):
  g,r,_=raw_gene_info(self.fixture(['9606\t1\tA\tEnsembl:ENSG00000000001\tprotein-coding','9606\t2\tB\tEnsembl:ENSG00000000002\tother','9606\t3\tC\tEnsembl:ENSG00000000002\tother']))
  rows,s=mapping([{'probe_id':str(i),'entrez_literal':str(i),'status':'single_numeric_entrez'} for i in range(1,5)],{'ENSG00000000001','ENSG00000000002'},g,r);self.assertEqual(s['unique_candidate_ensembl_genes'],1);self.assertEqual(s['probe_status_counts']['nonreciprocal_unique_xref'],2);self.assertEqual(s['probe_status_counts']['not_in_current_human_gene_info'],1)
 def test_diagnosis_privacy(self):
  with tempfile.TemporaryDirectory() as d:
   p=P.Path(d)/'LOCAL_ERRORS.txt';p.write_text("ValueError('bad gene_info header') /Users/private/person");x=old_diagnosis(p);self.assertEqual(x['codes'],['BAD_GENE_INFO_HEADER']);self.assertNotIn('private',json.dumps(x))
 def test_gzip(self):
  with tempfile.TemporaryDirectory() as d:
   p=P.Path(d)/'g.gz';p.write_bytes(b'<html>');self.assertRaises(gzip.BadGzipFile,raw_gene_info,p)
 def test_multiple_xref(self):
  g,r,_=raw_gene_info(self.fixture(['9606\t1\tA\tEnsembl:ENSG00000000001|Ensembl:ENSG00000000002\tother']));_,s=mapping([{'probe_id':'A','entrez_literal':'1','status':'single_numeric_entrez'}],{'ENSG00000000001'},g,r);self.assertEqual(s['probe_status_counts']['multiple_current_ensembl_xrefs'],1)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k,(name,h,root) in PARENTS.items():p.add_argument('--'+k,type=P.Path,default=locate(name,root))
 p.add_argument('--prior',type=P.Path,default=locate(PRIOR[0],PRIOR[2]));p.add_argument('--prior-run',type=P.Path);p.add_argument('--probe-map',type=P.Path);p.add_argument('--gene-info',type=P.Path);p.add_argument('--offline',action='store_true');p.add_argument('--refresh',action='store_true');p.add_argument('--output',type=P.Path,default=P.Path.home()/'P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE_RUNS');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
  if not result.wasSuccessful():return 2
  if a.prior.is_file() and all(getattr(a,k).is_file() for k in PARENTS):
   clinical,gpl=bind(a);_,ids,arr,common=load_catalog(a.qc);print('PARENT_CHECK PASS; PROBES',len(ids[arr]),'RNA_INTERSECTION',len(common),'CLINICAL_SHA256',hashlib.sha256(clinical).hexdigest())
  else:print('Parent check not run: exact archives not found')
  print('Live NCBI and local GPL map not exercised by self-test');return 0
 return run(a)
if __name__=='__main__':sys.exit(main())
