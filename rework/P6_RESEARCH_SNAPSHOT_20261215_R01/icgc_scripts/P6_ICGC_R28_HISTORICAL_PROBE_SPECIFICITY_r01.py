#!/usr/bin/env python3
"""Paper 6 ICGC: historical GeneID and reference probe-specificity evidence.
Outcome-blind. The R03 bridge is immutable; recovered mappings are sensitivity
candidates. GENCODE v19 membership is not proof of the actual ICGC gene build.
Probe search is exhaustive for full-length ungapped 0/1 substitutions against
GENCODE v50 transcripts on both strands, not a hybridization model.
"""
import argparse, collections as C, csv, datetime as dt, gzip, hashlib, io, json, pathlib as P, os, random, re, shutil, sys, tempfile, time, unittest, urllib.request, zipfile
PREFIX='P6_ICGC_R28_HISTORICAL_PROBE_SPECIFICITY'
PARENT_NAME='P6_ICGC_R28_GENE_BRIDGE_R03_TAXON_REPAIR_20261213T195012Z_udfrdz96_review.zip'
PARENT_SHA='e511622e762837a3bb05ccde07cfc5ab4864f582cd0a29a87ddf459af37e674b'
PARENT_ROOT='P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE_RUNS'
GENE_INFO_SHA='bbee9de74edd84dfa0739d4b000b01c973882967b83828a2dd7d220b484cccf7'
SNAPSHOT_DATE='20261213'
SOURCES={
 'history':('gene_history.gz','https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene_history.gz',1024**3),
 'archive':('gencode.v19.chr_patch_hapl_scaff.annotation.gtf.gz','https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_19/gencode.v19.chr_patch_hapl_scaff.annotation.gtf.gz',512*1024**2),
 'transcripts':('gencode.v50.transcripts.fa.gz','https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/gencode.v50.transcripts.fa.gz',1024**3)}
HISTORY_DOC='https://ftp.ncbi.nlm.nih.gov/gene/DATA/README'
GTF_DOC='https://www.gencodegenes.org/pages/data_format.html'
GCODE_DOC={'archive':'https://www.gencodegenes.org/human/release_19','transcripts':'https://www.gencodegenes.org/human/release_50'}

def need(condition, code):
 if not condition: raise ValueError(code)
def digest(b): return hashlib.sha256(b).hexdigest()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def jwrite(p,obj):p.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
def table(p,rows,fields):
 with p.open('x',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def ztable(z,n):
 with io.TextIOWrapper(z.open(n),encoding='utf-8',newline='') as f:
  r=csv.DictReader(f,delimiter='\t');need(r.fieldnames and len(set(r.fieldnames))==len(r.fieldnames),'BAD_TABLE_HEADER');rows=list(r)
  need(all(None not in x and None not in x.values() for x in rows),'BAD_TABLE_ROW');return rows

def load_gene_info(f):
 genes={};rev=C.defaultdict(set);taxa=C.Counter();seen=set()
 with gzip.GzipFile(fileobj=f) as gz,io.TextIOWrapper(gz,encoding='utf8') as t:
  h=next(t).rstrip('\r\n').split('\t');ix={k:h.index(k) for k in ('#tax_id','GeneID','Symbol','type_of_gene','dbXrefs')}
  for line in t:
   a=line.rstrip('\r\n').split('\t');need(len(a)==len(h),'GENE_INFO_WIDTH');g=a[ix['GeneID']];tax=a[ix['#tax_id']];need(g not in seen,'GENE_INFO_DUPLICATE');seen.add(g);taxa[tax]+=1
   if tax!='9606':continue
   es={s[8:] for s in a[ix['dbXrefs']].split('|') if re.fullmatch(r'Ensembl:ENSG\d{11}',s)}
   genes[g]=(a[ix['Symbol']],a[ix['type_of_gene']],es)
   for e in es:rev[e].add(g)
 return genes,rev,dict(taxa)
def reciprocal(g,genes,rev,common):
 if g not in genes:return '', '', 'NOT_IN_FROZEN_GENE_INFO'
 _,typ,es=genes[g]
 if len(es)!=1:return '',typ,'NO_UNIQUE_ENSEMBL_XREF'
 e=next(iter(es))
 if rev[e]!={g}:return e,typ,'NONRECIPROCAL_XREF'
 if e not in common:return e,typ,'OUTSIDE_COMMON_RNA'
 return e,typ,'CANDIDATE_RECIPROCAL_IN_COMMON_RNA'
def load_parent(p):
 need(sha(p)==PARENT_SHA,'PARENT_SHA_MISMATCH')
 with zipfile.ZipFile(p) as z:
  need(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'BAD_PARENT_ZIP')
  s=json.loads(z.read('SUMMARY.json'));b=json.loads(z.read('CURRENT_HUMAN_GENE_BRIDGE.json'))
  need(s['status']=='PASS_TAXON_FILTERED_MAPPING_EVIDENCE_HOLD_SCIENTIFIC_LOCKS' and s['errors']==0,'UNEXPECTED_PARENT_STATUS')
  need(digest(z.read('SCRIPT.py'))==s['script_sha256'] and digest(z.read('IDENTITY_ENDPOINT_EVIDENCE.json'))==s['clinical_evidence_sha256'],'PARENT_INTERNAL_HASH_MISMATCH')
  need(digest(z.read('Homo_sapiens.gene_info.gz'))==GENE_INFO_SHA==b['source']['sha256'],'GENE_INFO_HASH_MISMATCH')
  need(digest(z.read('PROBE_GENE_BRIDGE.tsv'))==b['probe_bridge_sha256'] and digest(z.read('RNA_GENE_BRIDGE.tsv'))==b['rna_bridge_sha256'],'BRIDGE_HASH_MISMATCH')
  probes=ztable(z,'PUBLIC_GPL10558_PROBE_MAP.tsv');pb=ztable(z,'PROBE_GENE_BRIDGE.tsv');rb=ztable(z,'RNA_GENE_BRIDGE.tsv')
  with z.open('Homo_sapiens.gene_info.gz') as f:genes,rev,taxa=load_gene_info(f)
 need(taxa=={'9606':194157,'63221':37,'741158':36},'UNEXPECTED_TAXON_COUNTS')
 pd={r['probe_id']:r for r in probes};bd={r['probe_id']:r for r in pb};common={r['ensembl_literal'] for r in rb}
 need(len(pd)==len(probes)==len(bd)==len(pb)==47265 and set(pd)==set(bd),'PROBE_SET_MISMATCH');need(len(common)==len(rb)==47358,'RNA_SET_MISMATCH')
 for p,r in pd.items():need(bool(re.fullmatch('[ACGT]{50}',r['sequence'].upper())) and r['entrez_literal']==bd[p]['historical_entrez'],'INVALID_PROBE')
 base={p:r['ensembl_candidate'] for p,r in bd.items() if r['status']=='candidate_reciprocal_xref_in_strict_rna'}
 need(len(base)==31179 and len(set(base.values()))==20157,'BASELINE_COUNT_MISMATCH')
 for p,e in base.items():need(reciprocal(pd[p]['entrez_literal'],genes,rev,common)[0::2]==(e,'CANDIDATE_RECIPROCAL_IN_COMMON_RNA'),'BASELINE_RECIPROCAL_MISMATCH')
 missing={r['historical_entrez'] for r in pb if r['status']=='not_in_current_human_gene_info'}
 need(len(missing)==7157 and all(g not in genes for g in missing),'MISSING_GENE_COUNT_MISMATCH')
 return pd,bd,rb,common,genes,rev,base,missing

def get_source(key,cache):
 name,url,cap=SOURCES[key];p=cache/name;receipt=cache/(name+'.receipt.json')
 if p.exists() or receipt.exists():
  need(p.is_file() and receipt.is_file(),'INCOMPLETE_CACHE_PAIR_'+key)
  d=json.loads(receipt.read_text());need(d['url']==url and d['bytes']==p.stat().st_size and d['sha256']==sha(p),'CACHE_BINDING_MISMATCH_'+key)
  return p,d
 # A failed/partial transfer never becomes the cached source.
 errors=[]
 print('DOWNLOAD_SOURCE:',key,url,flush=True)
 for attempt in range(2):
  fd,tmpname=tempfile.mkstemp(prefix=name+'.part_',dir=cache);os.close(fd);tmp=P.Path(tmpname)
  try:
   # Use file opened by path; mkstemp originally created it exclusively.
   req=urllib.request.Request(url,headers={'User-Agent':'Paper6-ICGC-public-reference-audit/1.0','Accept-Encoding':'identity'})
   with urllib.request.urlopen(req,timeout=120) as response,tmp.open('wb') as out:
    final=response.geturl();need(final==url,'UNEXPECTED_REDIRECT_'+key)
    ln=response.headers.get('Content-Length');n=0;h=hashlib.sha256()
    while True:
     b=response.read(1024*1024)
     if not b:break
     n+=len(b);need(n<=cap,'SOURCE_SIZE_CAP_'+key);out.write(b);h.update(b)
     if n//(64*1024**2)!=(n-len(b))//(64*1024**2):print('DOWNLOADED_MIB:',key,n//1024**2,flush=True)
    need(n>100 and (ln is None or int(ln)==n),'SOURCE_LENGTH_MISMATCH_'+key)
    d={'url':url,'retrieved_url':final,'retrieved_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'bytes':n,'sha256':h.hexdigest(),'last_modified':response.headers.get('Last-Modified',''),'etag':response.headers.get('ETag',''),'content_length':ln,'documentation':HISTORY_DOC if key=='history' else GCODE_DOC[key]}
   with tmp.open('rb') as f:need(f.read(2)==b'\x1f\x8b','NOT_GZIP_'+key)
   need(not p.exists() and not receipt.exists(),'CACHE_COLLISION_'+key);tmp.rename(p);jwrite(receipt,d);return p,d
  except Exception as e:errors.append(type(e).__name__+': '+str(e));tmp.unlink(missing_ok=True)
  if attempt==0:time.sleep(2)
 raise RuntimeError('SOURCE_DOWNLOAD_FAILED_'+key+': '+'; '.join(errors))

def read_history(p,minimum=1000):
 # NCBI GeneID is the replacement, Discontinued_GeneID the old record.
 history=C.defaultdict(set);rows=0;human=0
 with gzip.open(p,'rt',encoding='utf8',newline='') as f:
  h=next(f).rstrip('\r\n').split('\t');norm=[re.sub('[^a-z0-9]','',x.lower()) for x in h]
  expected=['taxid','geneid','discontinuedgeneid','discontinuedsymbol','discontinuedate'];need(norm==expected,'BAD_HISTORY_HEADER')
  for line in f:
   a=line.rstrip('\r\n').split('\t');rows+=1;need(len(a)==5,'BAD_HISTORY_WIDTH')
   if a[0]!='9606':continue
   human+=1;target,old,sym,date=a[1:];need(bool(re.fullmatch('[1-9][0-9]*',old)) and (target=='-' or bool(re.fullmatch('[1-9][0-9]*',target))) and bool(re.fullmatch('[0-9]{8}',date)),'BAD_HUMAN_HISTORY_ROW')
   history[old].add((target,sym,date))
 need(human>=minimum and rows>=human,'HISTORY_TOO_SMALL');return history,{'total_rows':rows,'human_rows':human,'unique_human_discontinued_ids':len(history),'conflicting_target_ids':sum(len({r[0] for r in v})>1 for v in history.values()),'complete_gzip_read':True}
def resolve(g,history,genes):
 chain=[g];dates=[];seen={g};current=g
 while current not in genes:
  records=history.get(current,set())
  if not records:return '',chain,dates,'NO_HISTORY_RECORD' if current==g else 'TERMINAL_NOT_IN_FROZEN_GENE_INFO'
  nextids={r[0] for r in records};dates.extend(r[2] for r in sorted(records))
  if len(nextids)!=1:return '',chain,dates,'AMBIGUOUS_REPLACEMENT'
  target=next(iter(nextids))
  if target=='-':return '',chain,dates,'DISCONTINUED_NO_REPLACEMENT'
  chain.append(target)
  if target in seen:return '',chain,dates,'CYCLE'
  seen.add(target);current=target
 if any(d>SNAPSHOT_DATE for d in dates):return current,chain,dates,'HISTORY_AFTER_FROZEN_SNAPSHOT'
 if current in history:return current,chain,dates,'CURRENT_ID_ALSO_IN_HISTORY'
 return current,chain,dates,'REPLACEMENT_IN_FROZEN_GENE_INFO' if current!=g else 'ALREADY_CURRENT'

def history_analysis(p,dest,missing,genes,rev,common,pd,bd,base):
 h,info=read_history(p);res={};rows=[]
 for g in sorted(missing,key=int):
  t,chain,dates,st=resolve(g,h,genes);e=typ='';mapping='NOT_EVALUATED'
  if st=='REPLACEMENT_IN_FROZEN_GENE_INFO':e,typ,mapping=reciprocal(t,genes,rev,common)
  res[g]={'old_entrez':g,'replacement_entrez':t,'chain':'|'.join(chain),'history_dates':'|'.join(sorted(set(dates))),'history_status':st,'ensembl_candidate':e,'gene_type':typ,'mapping_status':mapping};rows.append(res[g])
 table(dest/'HISTORICAL_GENE_ID_EVIDENCE.tsv',rows,list(rows[0]))
 # Include the public taxon-9606 history subset for independent verification.
 table(dest/'PUBLIC_NCBI_HUMAN_GENE_HISTORY.tsv',({'old_entrez':old,'replacement_entrez':a,'symbol':s,'date':d} for old in sorted(h,key=int) for a,s,d in sorted(h[old])),['old_entrez','replacement_entrez','symbol','date'])
 recovered={pid:res[r['historical_entrez']]['ensembl_candidate'] for pid,r in bd.items() if r['historical_entrez'] in res and r['status']=='not_in_current_human_gene_info' and res[r['historical_entrez']]['mapping_status']=='CANDIDATE_RECIPROCAL_IN_COMMON_RNA'}
 # Never rewrite the R03 bridge. A recovered probe is an alternate evidence stratum.
 need(not(set(recovered)&set(base)),'RECOVERY_OVERWRITES_BASELINE')
 info.update({'missing_historical_ids':len(missing),'history_status_counts':dict(C.Counter(r['history_status'] for r in rows)),'mapping_status_counts':dict(C.Counter(r['mapping_status'] for r in rows)),'recovered_probe_candidates':len(recovered),'recovered_unique_gene_candidates':len(set(recovered.values())),'new_gene_candidates_beyond_r03':len(set(recovered.values())-set(base.values())),'frozen_gene_info_date':SNAPSHOT_DATE,'scope':'history sensitivity evidence only'})
 jwrite(dest/'HISTORY_AUDIT.json',info);return recovered,info

def normgene(s):
 # Preserve pseudoautosomal loci instead of silently treating X and Y as identical.
 m=re.fullmatch(r'(ENSG\d{11}|ENSGR\d{10})(?:\.\d+)?(_PAR_Y)?',s)
 need(m is not None,'BAD_REFERENCE_GENE_ID '+s[:100]);return m.group(1)+(m.group(2) or '')
def gtf_genes(p,minimum=40000):
 genes=C.defaultdict(set);rows=0;head=[]
 with gzip.open(p,'rt',encoding='utf8',newline='') as f:
  for line in f:
   if line.startswith('#'):
    if len(head)<20:head.append(line.strip())
    continue
   a=line.rstrip('\r\n').split('\t');need(len(a)==9,'BAD_GTF_WIDTH');rows+=1
   if a[2]!='gene':continue
   g=re.search(r'(?:^|;\s*)gene_id "([^"]+)"',a[8]);t=re.search(r'(?:^|;\s*)gene_type "([^"]+)"',a[8]);need(g is not None and t is not None,'BAD_GTF_GENE_ATTRIBUTES');genes[normgene(g[1])].add(t[1])
 need(len(genes)>=minimum,'GTF_TOO_SMALL');return genes,{'feature_rows':rows,'unique_gene_ids':len(genes),'header':head,'complete_gzip_read':True}
def archive_analysis(p,dest,common,base,recovered):
 genes,info=gtf_genes(p);need(any('GRCh37' in s for s in info['header']),'GTF_BUILD_NOT_CONFIRMED')
 table(dest/'PUBLIC_GENCODE_V19_GENE_IDS.tsv',({'ensembl_id':g,'gene_types':'|'.join(sorted(t))} for g,t in sorted(genes.items())),['ensembl_id','gene_types'])
 info.update({'common_rna_literal_in_v19':len(common&set(genes)),'r03_genes_in_v19':len(set(base.values())&set(genes)),'r03_genes_coding_in_v19':sum(genes.get(g)=={'protein_coding'} for g in set(base.values())),'scope':'unversioned literal membership; not proof of original RNA-seq annotation'})
 if recovered is not None:info['history_candidates_in_v19']=len(set(recovered.values())&set(genes))
 jwrite(dest/'ARCHIVE_AUDIT.json',info);return genes,info

# For each 25-base half of a 50mer, every alignment start has one of its 11
# possible 15mer seed starts on our stride-11 grid. With <=1 substitution at
# least one half is exactly matched. Full ungapped Hamming verification follows.
K=15;STRIDE=11;OFFSETS=tuple(range(11))+tuple(range(25,36));RC=bytes.maketrans(b'ACGTRYMKBDHVN',b'TGCAYRKMVHDBN')
def rc(s):return s.translate(RC)[::-1]
def seed_index(q):
 index={}
 for i,s in enumerate(q):
  need(len(s)==50 and re.fullmatch(b'[ACGT]{50}',s) is not None,'BAD_QUERY_SEQUENCE')
  for off in OFFSETS:
   k=s[off:off+K];packed=i*64+off;old=index.get(k)
   if old is None:index[k]=packed
   elif isinstance(old,int):index[k]=[old,packed]
   else:old.append(packed)
 return index
def hamming01(a,b):
 if a==b:return 0
 n=0
 for x,y in zip(a,b):
  if x!=y:
   n+=1
   if n>1:return 2
 return n

def scan_sequence(seq,q,index):
 hits={}
 for s in (seq,rc(seq)):
  for pos in range(0,len(s)-K+1,STRIDE):
   matches=index.get(s[pos:pos+K]);
   if matches is None:continue
   if isinstance(matches,int):matches=(matches,)
   for packed in matches:
    i,off=divmod(packed,64);start=pos-off
    if start<0 or start+50>len(s) or hits.get(i)==0:continue
    d=hamming01(s[start:start+50],q[i]);
    if d<=1 and d<hits.get(i,2):hits[i]=d
 return hits

def fasta_records(p):
 with gzip.open(p,'rb') as f:
  header=None;chunks=[]
  for line in f:
   if line.startswith(b'>'):
    if header is not None:yield header,b''.join(chunks).upper()
    header=line[1:].strip().decode('ascii');chunks=[]
   else:
    need(header is not None,'FASTA_SEQUENCE_BEFORE_HEADER');chunks.append(line.strip())
  if header is not None:yield header,b''.join(chunks).upper()
def scan_reference(p,q,minimum=100000,progress=True):
 idx=seed_index(q);hits=[{} for _ in q];transcripts=set();genes=set();bases=0;ambiguous=0
 for header,seq in fasta_records(p):
  a=header.split('|');need(len(a)>=7 and bool(re.fullmatch(r'(?:ENST\d{11}|ENSTR\d{10})(?:\.\d+)?(?:_PAR_Y)?',a[0])),'BAD_FASTA_TRANSCRIPT_HEADER '+header[:180]);g=normgene(a[1]);need(a[0] not in transcripts,'DUPLICATE_FASTA_TRANSCRIPT_ID '+a[0]);transcripts.add(a[0]);genes.add(g)
  need(a[6].isdigit() and int(a[6])==len(seq) and len(seq)>0,'FASTA_LENGTH_MISMATCH '+a[0]+' expected='+a[6]+' observed='+str(len(seq)))
  need(re.fullmatch(b'[ACGTRYSWKMBDHVN]+',seq) is not None,'BAD_FASTA_BASES');bases+=len(seq);ambiguous+=len(seq)-sum(seq.count(x) for x in (b'A',b'C',b'G',b'T'))
  for i,d in scan_sequence(seq,q,idx).items():
   if d<hits[i].get(g,2):hits[i][g]=d
  if progress and len(transcripts)%50000==0:print('REFERENCE_TRANSCRIPTS:',len(transcripts),flush=True)
 need(len(transcripts)>=minimum,'FASTA_TOO_SMALL')
 return hits,genes,{'transcripts':len(transcripts),'gene_ids':len(genes),'bases':bases,'ambiguous_bases':ambiguous,'complete_gzip_read':True,'seed_k':K,'stride':STRIDE,'max_ungapped_substitutions':1,'both_orientations':True,'scope':'GENCODE v50 annotated transcriptome only; no indels, genomic unannotated targets, thermodynamics or >1 substitutions'}
def classify(expected,exact,near):
 if not expected:return 'NO_ANNOTATED_CANDIDATE'
 if expected not in exact:return 'INTENDED_NEAR_ONLY' if expected in near else 'INTENDED_NOT_HIT'
 if exact-{expected}:return 'EXACT_OTHER_GENE_HIT'
 if near-{expected}:return 'ONE_SUBSTITUTION_OTHER_GENE_HIT'
 return 'INTENDED_EXACT_NO_OTHER_WITHIN_ONE'
def specificity_analysis(p,dest,pd,base,recovered,archive,genes,bd):
 ids=sorted(pd);q=[pd[i]['sequence'].upper().encode('ascii') for i in ids];hits,refgenes,info=scan_reference(p,q)
 rows=[];counts=C.defaultdict(C.Counter);passing=C.defaultdict(set);passed_exact=C.defaultdict(set);coding=C.defaultdict(set)
 for pid,h in zip(ids,hits):
  exact={g for g,d in h.items() if d==0};near=set(h);e=base.get(pid,'');r='' if recovered is None else recovered.get(pid,'');target=e or r;st=classify(target,exact,near);group='R03_BASELINE' if e else 'HISTORY_CANDIDATE' if r else 'OTHER'
  counts[group][st]+=1
  if target and exact=={target}:passed_exact[group].add(target)
  if st=='INTENDED_EXACT_NO_OTHER_WITHIN_ONE':
   passing[group].add(target)
   if group=='R03_BASELINE' and bd[pid]['current_gene_type']=='protein-coding':coding[group].add(target)
  rows.append({'probe_id':pid,'source_contains_lowercase':str(int(pd[pid]['sequence']!=pd[pid]['sequence'].upper())),'r03_candidate':e,'history_candidate':r,'evidence_group':group,'expected_gene_in_v50':str(int(target in refgenes)) if target else '', 'expected_gene_in_v19':str(int(target in archive)) if target and archive is not None else '', 'exact_gene_hits':'|'.join(sorted(exact)), 'one_substitution_only_gene_hits':'|'.join(sorted(near-exact)), 'exact_gene_count':len(exact),'within_one_gene_count':len(near),'status':st})
 table(dest/'PROBE_REFERENCE_SPECIFICITY.tsv',rows,list(rows[0]));info.update({'all_probes':len(ids),'source_probes_containing_lowercase':sum(pd[i]['sequence']!=pd[i]['sequence'].upper() for i in ids),'status_counts':{k:dict(v) for k,v in counts.items()},'genes_with_at_least_one_exact_unique_probe':{k:len(v) for k,v in passed_exact.items()},'genes_with_at_least_one_exact_and_no_other_within_one_probe':{k:len(v) for k,v in passing.items()},'r03_coding_genes_with_at_least_one_exact_and_no_other_within_one_probe':len(coding['R03_BASELINE']),'r03_expected_genes_present_in_v50':len(set(base.values())&refgenes),'r03_coding_strict_probe_genes_also_coding_in_v19':sum(archive.get(g)=={'protein_coding'} for g in coding['R03_BASELINE']) if archive is not None else None,'history_evidence_available':recovered is not None,'v19_evidence_available':archive is not None})
 jwrite(dest/'PROBE_SPECIFICITY_AUDIT.json',info);return info

def locate():
 h=P.Path.home();opts=sorted((h/PARENT_ROOT).glob('*/'+PARENT_NAME))+[h/'Downloads'/PARENT_NAME]
 return next((p for p in opts if p.is_file()),opts[-1])
def run(a):
 a.output.mkdir(parents=True,exist_ok=True);cache=a.output/'_public_cache';cache.mkdir(exist_ok=True);dest=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output));print('RUN_DIR:',dest,flush=True)
 report={'parent_sha256':PARENT_SHA,'script_sha256':sha(P.Path(__file__)),'feature_lock':'HOLD','endpoint_lock':'HOLD','identity_lock':'HOLD','no_modeling':True,'steps':{},'sources':{}};errors=[]
 def fail(stage,e):
  report['steps'][stage]='HOLD';msg=str(e);safe=re.match(r'^[A-Z][A-Z0-9_]+',msg);errors.append({'stage':stage,'exception_type':type(e).__name__,'code':safe[0] if safe else 'SEE_LOCAL_ERRORS'});
  with (dest/'LOCAL_ERRORS.txt').open('a',encoding='utf8') as f:f.write(stage+': '+repr(e)+'\n')
  if stage!='PARENT_BINDING' and safe and (safe[0].startswith(('BAD_FASTA_','BAD_REFERENCE_','FASTA_LENGTH_','DUPLICATE_FASTA_'))):errors[-1]['public_diagnostic']=msg[:240]
  print('HOLD:',stage,errors[-1]['code'],flush=True)
 try:pd,bd,rb,common,genes,rev,base,missing=load_parent(a.parent);report['steps']['PARENT_BINDING']='PASS'
 except Exception as e:fail('PARENT_BINDING',e)
 if report['steps'].get('PARENT_BINDING')=='PASS':
  recovered=None;archive=None
  for key,stage in [('history','HISTORICAL_ENTREZ'),('archive','GRCH37_MEMBERSHIP'),('transcripts','PROBE_REFERENCE_SPECIFICITY')]:
   try:
    p,receipt=get_source(key,cache);report['sources'][key]=receipt;print('SOURCE:',key,receipt['bytes'],receipt['sha256'],flush=True)
    if key=='history':recovered,info=history_analysis(p,dest,missing,genes,rev,common,pd,bd,base)
    elif key=='archive':archive,info=archive_analysis(p,dest,common,base,recovered)
    else:info=specificity_analysis(p,dest,pd,base,recovered,archive,genes,bd)
    report['steps'][stage]='PASS_EVIDENCE'
   except Exception as e:fail(stage,e)
 report['public_evidence_sha256']={p.name:sha(p) for p in sorted(dest.iterdir()) if p.name.startswith('PUBLIC_') or p.name.endswith('_EVIDENCE.tsv') or p.name=='PROBE_REFERENCE_SPECIFICITY.tsv'}
 report['status']='PASS_REFERENCE_EVIDENCE_HOLD_SCIENTIFIC_LOCKS' if not errors else 'PARTIAL_REFERENCE_EVIDENCE_HOLD_SCIENTIFIC_LOCKS';report['errors']=len(errors);jwrite(dest/'SUMMARY.json',report);jwrite(dest/'ERRORS.json',errors);shutil.copyfile(P.Path(__file__),dest/'SCRIPT.py')
 # Only public mapping evidence. No patient data, reference FASTA or private local log.
 allowed=['SUMMARY.json','ERRORS.json','SCRIPT.py','HISTORY_AUDIT.json','HISTORICAL_GENE_ID_EVIDENCE.tsv','PUBLIC_NCBI_HUMAN_GENE_HISTORY.tsv','ARCHIVE_AUDIT.json','PUBLIC_GENCODE_V19_GENE_IDS.tsv','PROBE_SPECIFICITY_AUDIT.json','PROBE_REFERENCE_SPECIFICITY.tsv']
 zp=dest/(dest.name+'_review.zip')
 with zipfile.ZipFile(zp,'x',compression=zipfile.ZIP_DEFLATED) as z:
  for n in allowed:
   if (dest/n).is_file():z.write(dest/n,n)
 print('STATUS:',report['status'],flush=True);print('REVIEW_ZIP:',zp,flush=True);return 2 if errors else 0

class Tests(unittest.TestCase):
 def test_history_chain(self):
  g={'3':('A','protein-coding',{'ENSG00000000001'})};h={'1':{('2','A','20130101')},'2':{('3','B','20190101')}};self.assertEqual(resolve('1',h,g),('3',['1','2','3'],['20130101','20190101'],'REPLACEMENT_IN_FROZEN_GENE_INFO'))
 def test_history_ambiguous_cycle_missing(self):
  self.assertEqual(resolve('1',{'1':{('2','A','20130101'),('3','A','20130101')}},{})[-1],'AMBIGUOUS_REPLACEMENT');self.assertEqual(resolve('1',{'1':{('1','A','20130101')}},{})[-1],'CYCLE');self.assertEqual(resolve('1',{'1':{('-','A','20130101')}},{})[-1],'DISCONTINUED_NO_REPLACEMENT');self.assertEqual(resolve('1',{}, {})[-1],'NO_HISTORY_RECORD')
 def test_history_after_snapshot(self):self.assertEqual(resolve('1',{'1':{('2','A','20261214')}},{'2':None})[-1],'HISTORY_AFTER_FROZEN_SNAPSHOT')
 def test_history_file(self):
  with tempfile.TemporaryDirectory() as d:
   p=P.Path(d)/'x.gz'
   with gzip.open(p,'wt') as f:f.write('#tax_id\tGeneID\tDiscontinued_GeneID\tDiscontinued_Symbol\tDiscontinue_Date\n9606\t2\t1\tA\t20130101\n63221\t4\t3\tB\t20130101\n')
   h,s=read_history(p,1);self.assertEqual(set(h),{'1'});self.assertEqual(s['total_rows'],2)
 def test_gtf(self):
  with tempfile.TemporaryDirectory() as d:
   p=P.Path(d)/'x.gz'
   with gzip.open(p,'wt') as f:f.write('##GRCh37\nchr1\tHAVANA\tgene\t1\t100\t.\t+\t.\tgene_id "ENSG00000000001.2"; gene_type "protein_coding";\n')
   g,s=gtf_genes(p,1);self.assertEqual(g,{'ENSG00000000001':{'protein_coding'}})
 def test_gene_id_par(self):self.assertEqual(normgene('ENSG00000000001.2_PAR_Y'),'ENSG00000000001_PAR_Y');self.assertEqual(normgene('ENSGR0000000001.2'),'ENSGR0000000001')
 def test_all_offsets_all_single_substitutions(self):
  rng=random.Random(55);q=[bytes(rng.choice(b'ACGT') for _ in range(50))];idx=seed_index(q)
  for off in range(11):
   for m in range(50):
    a=bytearray(q[0]);a[m]=next(x for x in b'ACGT' if x!=a[m]);s=b'N'*off+bytes(a)+b'N'*11
    self.assertEqual(scan_sequence(s,q,idx).get(0),1);self.assertEqual(scan_sequence(rc(s),q,idx).get(0),1)
   self.assertEqual(scan_sequence(b'N'*off+q[0],q,idx).get(0),0)
 def test_vs_brute_force(self):
  rng=random.Random(122);qs=[bytes(rng.choice(b'ACGT') for _ in range(50)) for _ in range(50)];idx=seed_index(qs)
  for trial in range(20):
   s=bytearray(bytes(rng.choice(b'ACGT') for _ in range(10)))
   for i in rng.sample(range(50),5):
    a=bytearray(qs[i]);
    for m in rng.sample(range(50),rng.randrange(3)):a[m]=next(x for x in b'ACGT' if x!=a[m])
    s.extend(rc(bytes(a)) if rng.randrange(2) else a);s.extend(b'NNNNN')
   s=bytes(s);expected={}
   for i,q in enumerate(qs):
    d=min(sum(x!=y for x,y in zip(t[k:k+50],q)) for t in (s,rc(s)) for k in range(len(t)-49))
    if d<=1:expected[i]=d
   self.assertEqual(scan_sequence(s,qs,idx),expected)
 def test_reference_file(self):
  q=b'ACGT'*12+b'AC';other=bytearray(q);other[0]=ord('T')
  with tempfile.TemporaryDirectory() as d:
   p=P.Path(d)/'x.gz'
   with gzip.open(p,'wb') as f:
    for i,s in enumerate([q,bytes(other)],1):f.write(f'>ENST{i:011d}.1|ENSG{i:011d}.1|-|-|T|G|50|protein_coding|\n'.encode()+s+b'\n')
   hits,g,info=scan_reference(p,[q],minimum=2,progress=False);self.assertEqual(hits,[{'ENSG00000000001':0,'ENSG00000000002':1}]);self.assertEqual(classify('ENSG00000000001',{'ENSG00000000001'},set(hits[0])),'ONE_SUBSTITUTION_OTHER_GENE_HIT')
 def test_classification(self):
  self.assertEqual(classify('A',{'A'},{'A'}),'INTENDED_EXACT_NO_OTHER_WITHIN_ONE');self.assertEqual(classify('A',{'A','B'},{'A','B'}),'EXACT_OTHER_GENE_HIT');self.assertEqual(classify('A',set(),{'A'}),'INTENDED_NEAR_ONLY');self.assertEqual(classify('A',{'B'},{'B'}),'INTENDED_NOT_HIT')

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--parent',type=P.Path,default=locate());ap.add_argument('--output',type=P.Path,default=P.Path.home()/'P6_ICGC_R28_HISTORICAL_PROBE_SPECIFICITY_RUNS');ap.add_argument('--self-test',action='store_true');ap.add_argument('--check-parent',action='store_true');a=ap.parse_args()
 if a.self_test:return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful() else 1
 if a.check_parent:load_parent(a.parent);print('PASS_PARENT_BINDING');return 0
 return run(a)
if __name__=='__main__':sys.exit(main())
