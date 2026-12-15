#!/usr/bin/env python3
"""R03: repair the exact R02 NCBI snapshot using an explicit taxon-9606 filter. No downloads, R, modeling or scientific locks."""
import argparse, collections as C, csv, datetime as dt, gzip, hashlib, io, json, math, pathlib as P, re, shutil, statistics, subprocess, sys, tempfile, unittest, urllib.request, urllib.error, zipfile, time
PREFIX='P6_ICGC_R28_GENE_BRIDGE_R03_TAXON_REPAIR'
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
R02=('P6_ICGC_R28_GENE_BRIDGE_R02_REPAIR_20261213T194525Z__nqt2tbl_review.zip','8366d8ca26ef1044eb2598f9c999f294aa85a53665c6ff3c96990cfa8e4b3c72',PRIOR[2])
R02_SCRIPT_SHA='6767ecb17f5f13c73cf6638ff94523c2dd1332270d463269ad83ab3362df682c'
SOURCE_SHA='bbee9de74edd84dfa0739d4b000b01c973882967b83828a2dd7d220b484cccf7'
SOURCE_BYTES=5185633
HUMAN_TAXON='9606'
KNOWN_EXCLUDED_TAXA={
 '63221':{'name':'Homo sapiens neanderthalensis','source':'https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id=63221'},
 '741158':{'name':"Homo sapiens subsp. 'Denisova'",'source':'https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id=741158'}}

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

def raw_gene_info(p, taxonomy_audit=None):
 # Parse every row to EOF (gzip CRC and row width); only taxon 9606 can enter the bridge.
 # Known archaic-human rows are excluded. Unknown taxa are counted through EOF, then HOLD.
 genes={};reverse=C.defaultdict(set);lines=0;taxa=C.Counter();seen_gene_ids=set();unknown=C.Counter();first={}
 with gzip.open(p,'rt',encoding='utf-8-sig',newline='') as f:
  head=f.readline().rstrip('\r\n').split('\t')
  needed={'#tax_id','GeneID','Symbol','dbXrefs','type_of_gene'}
  gate(needed<=set(head) and len(set(head))==len(head),'BAD_GENE_INFO_HEADER',columns=len(head))
  ix={k:head.index(k) for k in needed}
  for ln,line in enumerate(f,2):
   a=line.rstrip('\r\n').split('\t');lines+=1
   gate(len(a)==len(head),'GENE_INFO_ROW_WIDTH',line=ln,expected=len(head),observed=len(a))
   tax=a[ix['#tax_id']]
   gate(bool(re.fullmatch('[1-9][0-9]*',tax)),'BAD_TAXON_ID',line=ln)
   taxa[tax]+=1;first.setdefault(tax,ln)
   g=a[ix['GeneID']];gate(bool(re.fullmatch('[1-9][0-9]*',g)),'BAD_GENE_ID',line=ln)
   gate(g not in seen_gene_ids,'DUPLICATE_GENE_ID',line=ln);seen_gene_ids.add(g)
   if tax!=HUMAN_TAXON:
    if tax not in KNOWN_EXCLUDED_TAXA:unknown[tax]+=1
    continue
   ens={v.split(':',1)[1] for v in a[ix['dbXrefs']].split('|') if re.fullmatch(r'Ensembl:ENSG\d{11}',v)}
   genes[g]=(a[ix['Symbol']],a[ix['type_of_gene']],ens)
   for e in ens:reverse[e].add(g)
 info={'rows':lines,'taxonomy_counts':dict(taxa),'first_line_by_taxon':first,'human_rows':len(genes),
       'excluded_rows':lines-len(genes),'included_taxon':HUMAN_TAXON,'known_excluded_taxa':KNOWN_EXCLUDED_TAXA,
       'unknown_taxa':dict(unknown),'header':head,'complete_gzip_read':True,
       'status':'HOLD_UNKNOWN_TAXA' if unknown else ('PASS' if genes else 'HOLD_NO_HUMAN_ROWS')}
 if taxonomy_audit is not None:dump(taxonomy_audit,info)
 gate(not unknown,'UNEXPECTED_TAXON',unknown_taxonomy_counts=dict(unknown),taxonomy_counts=dict(taxa))
 gate(bool(genes),'EMPTY_GENE_INFO')
 gate(len(genes)==taxa[HUMAN_TAXON] and lines==sum(taxa.values()),'TAXON_ACCOUNTING_MISMATCH')
 return genes,reverse,info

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

def bind_r02(a,clinical):
 r=read_parent(a.r02,R02[1])
 gate(r['script_sha256']==R02_SCRIPT_SHA and r['status']=='HOLD','UNEXPECTED_R02_STATUS')
 gate(r['parent_sha256']==dict({k:v[1] for k,v in PARENTS.items()},identity_r01=PRIOR[1]),'R02_PARENT_BINDING_MISMATCH')
 gate(r['steps']=={'CLINICAL_EVIDENCE':'PRESERVED_BYTE_IDENTICAL','GENE_INFO_SOURCE':'HOLD','PARENT_BINDING':'PASS','PROBE_AND_RNA_CATALOG':'PASS'},'UNEXPECTED_R02_STEPS')
 gate(r['clinical_evidence_sha256']==hashlib.sha256(clinical).hexdigest(),'R02_CLINICAL_HASH_MISMATCH')
 with zipfile.ZipFile(a.r02) as z:
  gate(hashlib.sha256(z.read('SCRIPT.py')).hexdigest()==R02_SCRIPT_SHA,'R02_SCRIPT_HASH_MISMATCH')
  gate(z.read('IDENTITY_ENDPOINT_EVIDENCE.json')==clinical,'R02_CLINICAL_BYTES_MISMATCH')
  errors=json.loads(z.read('ERRORS.json'));receipt=json.loads(z.read('SOURCE_RECEIPT.json'));attempts=json.loads(z.read('SOURCE_ATTEMPTS.json'))
 gate(errors==[{'code':'UNEXPECTED_TAXON','details':{'line':194159,'taxon':'63221'},'exception_type':'GateError','stage':'GENE_INFO_SOURCE'}],'UNEXPECTED_R02_ERROR')
 gate(receipt['sha256']==SOURCE_SHA and receipt['bytes']==SOURCE_BYTES and receipt['mode']=='fresh_official_download' and receipt['source_url']==receipt['retrieved_url']==URL,'UNEXPECTED_R02_SOURCE_RECEIPT')
 gate(len(attempts)==2 and attempts[1]['source']==receipt and all(x['source']['sha256']==SOURCE_SHA and x['source']['bytes']==SOURCE_BYTES and x['diagnostic']['code']=='UNEXPECTED_TAXON' and x['diagnostic']['details']=={'line':194159,'taxon':'63221'} for x in attempts),'R02_ATTEMPTS_MISMATCH')
 return receipt,errors,attempts

def copy_snapshot(candidates,dest,expected_sha,expected_bytes):
 # Prefer R02, but the byte-identical R01 cache is equally valid. Never fetch a newer version.
 attempts=[]
 for label,p in candidates:
  if not p.is_file():attempts.append({'candidate':label,'status':'MISSING'});continue
  n=p.stat().st_size;h=sha(p)
  if n!=expected_bytes or h!=expected_sha:
   attempts.append({'candidate':label,'status':'HASH_OR_SIZE_MISMATCH','bytes':n,'sha256':h});continue
  with p.open('rb') as f,dest.open('xb') as out:shutil.copyfileobj(f,out)
  gate(dest.stat().st_size==expected_bytes and sha(dest)==expected_sha,'SNAPSHOT_COPY_HASH_MISMATCH')
  attempts.append({'candidate':label,'status':'PASS','bytes':n,'sha256':h});return label,attempts
 return None,attempts

def source_and_parse(a,dest,receipt):
 old2=a.r02_run or previous_dir(a.r02,R02[2]);old1=a.prior_run or previous_dir(a.prior,PRIOR[2])
 candidates=[('R02_local_cache',old2/'Homo_sapiens.gene_info.gz'),('R01_local_cache',old1/'Homo_sapiens.gene_info.gz')]
 if a.gene_info:candidates=[('explicit_local_file',a.gene_info)]
 p=dest/'Homo_sapiens.gene_info.gz';selected,attempts=copy_snapshot(candidates,p,SOURCE_SHA,SOURCE_BYTES)
 dump(dest/'SOURCE_ATTEMPTS.json',attempts)
 gate(selected is not None,'EXACT_R02_NCBI_SNAPSHOT_MISSING_OR_MISMATCH')
 meta={'mode':'receipt_bound_exact_R02_snapshot','cache_candidate':selected,'sha256':SOURCE_SHA,'bytes':SOURCE_BYTES,'original_receipt':receipt,'no_new_download':True}
 dump(dest/'SOURCE_RECEIPT.json',meta)
 genes,rev,info=raw_gene_info(p,dest/'TAXONOMY_AUDIT.json')
 gate(info['first_line_by_taxon'].get('63221')==194159,'R02_TAXON_DIAGNOSTIC_NOT_REPRODUCED')
 return genes,rev,info,meta

def run(a):
 a.output.mkdir(parents=True,exist_ok=True);dest=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output));print('RUN_DIR:',dest,flush=True)
 report={'status':'HOLD','identity_lock':'HOLD','endpoint_lock':'HOLD','feature_lock':'HOLD','no_modeling':True,'steps':{},'script_sha256':sha(P.Path(__file__)),'parent_sha256':dict({k:v[1] for k,v in PARENTS.items()},identity_r01=PRIOR[1],gene_bridge_r02=R02[1]),'no_network':True};errors=[];stage='PARENT_BINDING'
 try:
  clinical,gpl=bind(a);(dest/'IDENTITY_ENDPOINT_EVIDENCE.json').write_bytes(clinical);report['clinical_evidence_sha256']=hashlib.sha256(clinical).hexdigest();report['steps'][stage]='PASS';report['steps']['CLINICAL_EVIDENCE']='PRESERVED_BYTE_IDENTICAL'
  stage='R02_BINDING';receipt,prior_errors,prior_attempts=bind_r02(a,clinical);report['steps'][stage]='PASS';dump(dest/'R02_SOURCE_EVIDENCE.json',{'receipt':receipt,'errors':prior_errors,'attempts':prior_attempts})
  stage='PROBE_AND_RNA_CATALOG';probes,common,strata,ids,arr=map_inputs(a,gpl);report['steps'][stage]='PASS'
  # Include only a verified public GPL probe annotation, never patient data.
  probe_src=a.probe_map or previous_dir(a.lineage,PARENTS['lineage'][2])/'LOCAL_GPL10558_PROBE_MAP.tsv'
  probe_copy=dest/'PUBLIC_GPL10558_PROBE_MAP.tsv';shutil.copyfile(probe_src,probe_copy)
  gate(sha(probe_copy)==gpl['local_map_sha256'],'PROBE_MAP_COPY_HASH_MISMATCH')
  stage='GENE_INFO_SOURCE';genes,rev,info,meta=source_and_parse(a,dest,receipt);report['steps'][stage]='PASS_EVIDENCE'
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
  report['status']='PASS_TAXON_FILTERED_MAPPING_EVIDENCE_HOLD_SCIENTIFIC_LOCKS'
 except Exception as e:
  report['steps'][stage]='HOLD';errors.append(diagnosis(e,stage));(dest/'LOCAL_ERRORS.txt').write_text(repr(e)+'\n',encoding='utf-8')
 report['errors']=len(errors);dump(dest/'SUMMARY.json',report);dump(dest/'ERRORS.json',errors);(dest/'SCRIPT.py').write_bytes(P.Path(__file__).read_bytes())
 zp=dest/(dest.name+'_review.zip')
 allowed=['SUMMARY.json','ERRORS.json','R02_SOURCE_EVIDENCE.json','SOURCE_ATTEMPTS.json','SOURCE_RECEIPT.json','TAXONOMY_AUDIT.json','IDENTITY_ENDPOINT_EVIDENCE.json','CURRENT_HUMAN_GENE_BRIDGE.json','PROBE_GENE_BRIDGE.tsv','RNA_GENE_BRIDGE.tsv','PUBLIC_GPL10558_PROBE_MAP.tsv','Homo_sapiens.gene_info.gz','SCRIPT.py']
 with zipfile.ZipFile(zp,'x',compression=zipfile.ZIP_DEFLATED) as z:
  for n in allowed:
   if (dest/n).is_file():
    if n=='Homo_sapiens.gene_info.gz' and sha(dest/n)!=SOURCE_SHA:continue
    if n=='PUBLIC_GPL10558_PROBE_MAP.tsv' and sha(dest/n)!=gpl['local_map_sha256']:continue
    z.write(dest/n,n)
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

 def test_known_taxa_excluded(self):
  g,r,info=raw_gene_info(self.fixture(['9606\t1\tA\tEnsembl:ENSG00000000001\tprotein-coding','63221\t2\tB\tEnsembl:ENSG00000000001\tother','741158\t3\tC\tEnsembl:ENSG00000000002\tother','9606\t4\tD\t-\tother']))
  self.assertEqual(set(g),{'1','4'});self.assertEqual(dict(r),{'ENSG00000000001':{'1'}});self.assertEqual(info['excluded_rows'],2);self.assertEqual(info['human_rows'],2);self.assertEqual(info['rows'],4)
 def test_unknown_taxa_full_audit(self):
  with tempfile.TemporaryDirectory() as d:
   p=P.Path(d)/'audit.json';f=self.fixture(['9606\t1\tA\t-\tother','10090\t2\tB\t-\tother','63221\t3\tC\t-\tother','9615\t4\tD\t-\tother','10090\t5\tE\t-\tother'])
   with self.assertRaisesRegex(GateError,'UNEXPECTED_TAXON'):raw_gene_info(f,p)
   x=json.loads(p.read_text());self.assertEqual(x['unknown_taxa'],{'10090':2,'9615':1});self.assertEqual(x['rows'],5);self.assertTrue(x['complete_gzip_read'])
 def test_duplicate_excluded_taxon(self):
  with self.assertRaisesRegex(GateError,'DUPLICATE_GENE_ID'):raw_gene_info(self.fixture(['9606\t1\tA\t-\tother','63221\t1\tB\t-\tother']))
 def test_empty_human(self):
  with self.assertRaisesRegex(GateError,'EMPTY_GENE_INFO'):raw_gene_info(self.fixture(['63221\t1\tB\t-\tother']))
 def test_cache_copy(self):
  with tempfile.TemporaryDirectory() as d:
   d=P.Path(d);p=d/'exact';p.write_bytes(b'snapshot');bad=d/'bad';bad.write_bytes(b'wrong');q=d/'copy';label,attempts=copy_snapshot([('missing',d/'missing'),('bad',bad),('good',p)],q,sha(p),p.stat().st_size)
   self.assertEqual(label,'good');self.assertEqual(q.read_bytes(),p.read_bytes());self.assertEqual([x['status'] for x in attempts],['MISSING','HASH_OR_SIZE_MISMATCH','PASS'])
   label,attempts=copy_snapshot([('bad',bad)],d/'no_copy',sha(p),p.stat().st_size);self.assertIsNone(label);self.assertFalse((d/'no_copy').exists())
 def test_truncated_after_valid_row(self):
  p=self.fixture(['9606\t1\tA\t-\tother','63221\t2\tB\t-\tother']);p.write_bytes(p.read_bytes()[:-5])
  with self.assertRaises((EOFError,gzip.BadGzipFile)):raw_gene_info(p)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k,(name,h,root) in PARENTS.items():p.add_argument('--'+k,type=P.Path,default=locate(name,root))
 p.add_argument('--prior',type=P.Path,default=locate(PRIOR[0],PRIOR[2]));p.add_argument('--r02',type=P.Path,default=locate(R02[0],R02[2]));p.add_argument('--r02-run',type=P.Path);p.add_argument('--prior-run',type=P.Path);p.add_argument('--probe-map',type=P.Path);p.add_argument('--gene-info',type=P.Path);p.add_argument('--output',type=P.Path,default=P.Path.home()/'P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE_RUNS');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
  if not result.wasSuccessful():return 2
  if a.prior.is_file() and a.r02.is_file() and all(getattr(a,k).is_file() for k in PARENTS):
   clinical,gpl=bind(a);receipt,_,_=bind_r02(a,clinical);_,ids,arr,common=load_catalog(a.qc);print('PARENT_CHECK PASS (5 archives); PROBES',len(ids[arr]),'RNA_INTERSECTION',len(common),'CLINICAL_SHA256',hashlib.sha256(clinical).hexdigest(),'SOURCE_SHA256',receipt['sha256'])
  else:print('Parent check not run: exact archives not found')
  print('Exact local NCBI snapshot and GPL map are exercised only by the full run; no network.');return 0
 return run(a)
if __name__=='__main__':sys.exit(main())
