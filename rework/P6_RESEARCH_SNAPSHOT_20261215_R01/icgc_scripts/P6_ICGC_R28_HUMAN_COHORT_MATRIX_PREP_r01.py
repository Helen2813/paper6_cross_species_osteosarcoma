#!/usr/bin/env python3
"""Read-only preparation of human cohort candidates and outcome-blind expression bases.
No network, modeling, endpoint adjudication, independence or orthology lock.
"""
import argparse, collections as C, csv, datetime as dt, gzip, hashlib, io, json, math, pathlib as P, statistics, tempfile, unittest, zipfile, sys
PREFIX='P6_ICGC_R28_HUMAN_COHORT_MATRIX_PREP'
PARENTS={
 'inventory':('P6_ICGC_R28_FULL_INVENTORY_SCHEMA_20261213T042703Z_04ze0xss_review.zip','95a68d5a663f46ccc6e951c8b85f9ab63859fc6e77bd1ea07748fd4fb44c350e','P6_ICGC_R28_FULL_INVENTORY_RUNS'),
 'qc':('P6_ICGC_R28_FULL_EXPRESSION_QC_R02_REPAIR_20261213T150755Z_gpcyp0iy_review.zip','5cacc0d4535c4f05991a4541c4a5fc64d85951ce3e7d73fe27fa2eab598c14fd','P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS'),
 'provenance':('P6_ICGC_R28_ENDPOINT_PROVENANCE_GATE_20261213T152954Z_0hi0me4f_review.zip','a6fc03984e3f6984a4e580fd78aad87da186f088280e96a25222bd3b7de0490f','P6_ICGC_R28_ENDPOINT_PROVENANCE_RUNS'),
 'lineage':('P6_ICGC_R28_LINEAGE_ANNOTATION_R02_REPAIR_20261213T164848Z_2_trglj2_review.zip','b7a90a6853356cf533807473ba48198fc67d044e1234cb71349658c282e31beb','P6_ICGC_R28_LINEAGE_ANNOTATION_RUNS'),
 'identity':('P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE_20261213T170319Z_5re7tzm8_review.zip','a57c1a2f3b5b161835767090c1425b9c2372cd949cd09140364e0f824cb30794','P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE_RUNS'),
 'panels':('P6_ICGC_R28_PANEL_ORTHOLOGY_RECON_20261213T202912Z_ycgcherk_review.zip','4ce19f97c2b266faacc9d425088dbbc3d6a4d3f8f784a06aef667058cb6a99f1','P6_ICGC_R28_PANEL_ORTHOLOGY_RECON_RUNS')}
PROJECTS={'PACA-AU','PACA-CA','OV-AU'}; EXPR={'exp_array','exp_seq'}
KEYS=('project','type','donor','sample','specimen','analysis','gene_model','platform','normalization','assembly')
RAWKEYS=('icgc_sample_id','icgc_specimen_id','analysis_id','gene_model','platform','normalization_algorithm','assembly_version')
STRAT=('project','type','platform','gene_model','normalization','assembly')
A04='A04_DUAL_CODING_STRICT_PROBE';H02='H02_EXPANDED_DUAL_CODING_STRICT_PROBE';R00='R00_RNA_LITERAL_COMMON';R03='R03_RNA_DUAL_CODING'
RULES={
 'AU_PDAC_SOLID':'PACA-AU; primary solid; exact Pancreatic Ductal Adenocarcinoma',
 'AU_ALL_PRIMARY':'PACA-AU; both primary labels',
 'CA_8500_3_PRIMARY':'PACA-CA; both primary labels; exact 8500/3; code not independently adjudicated',
 'CA_ALL_PRIMARY':'PACA-CA; both primary labels',
 'CA_PRIMARY_SOLID':'PACA-CA; primary solid only; histology may be missing',
 'OV_8441_3_SOLID':'OV-AU; primary solid; exact 8441/3',
 'OV_8441_3_GRADE3_SOLID':'OV-AU; primary solid; exact 8441/3; literal grade 3; not HGSOC assertion',
 'OV_ALL_PRIMARY':'OV-AU; both primary labels'}

def req(ok,msg):
 if not ok:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def shafile(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False);f.write('\n')
def table(b):
 r=csv.DictReader(io.StringIO(b.decode('utf-8-sig')),delimiter='\t');req(r.fieldnames and len(r.fieldnames)==len(set(r.fieldnames)),'invalid TSV header');a=list(r);req(all(None not in x and None not in x.values() for x in a),'invalid TSV row width');return a
def tsv(p,fields,rr):
 with p.open('x',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fields,delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rr)
def num(v):
 try:
  x=float(v);return x if math.isfinite(x) else None
 except (ValueError,TypeError):return None
def pos(v):
 n=num(v);return n if n is not None and n>0 else None
def locate(name,root):
 h=P.Path.home();opts=[h/'Downloads'/name]+sorted((h/root).glob('*/'+name));return next((x for x in opts if x.is_file()),opts[0])
def localfile(explicit,anchor,rel,root):
 if explicit:return explicit
 opts=[anchor.parent/rel]+sorted((P.Path.home()/root).glob('*/'+rel));return next((p for p in opts if p.is_file()),opts[0])
def read_parent(p,expected):
 req(p.is_file(),'PARENT_MISSING '+p.name);req(shafile(p)==expected,'PARENT_SHA_MISMATCH '+p.name)
 with zipfile.ZipFile(p) as z:req(z.testzip() is None and len(set(z.namelist()))==len(z.namelist()),'PARENT_ZIP_INVALID');return json.loads(z.read('SUMMARY.json'))
def load(a):
 s={k:read_parent(getattr(a,k),v[1]) for k,v in PARENTS.items()}
 req(s['qc']['verified_objects']==6322 and s['qc']['errors']==0 and s['provenance']['profiles']==736 and s['lineage']['steps']['PARENT_AND_LOCAL_PROFILE_BINDING'].startswith('PASS') and s['identity']['steps']['IDENTITY_ENDPOINT_EVIDENCE']=='PASS_EVIDENCE' and s['panels']['steps']['PUBLIC_PANEL_EVIDENCE']=='PASS','parent state mismatch')
 with zipfile.ZipFile(a.inventory) as z:
  manifest={r['key']:r for r in table(gzip.decompress(z.read('OBJECT_MANIFEST.tsv.gz')))}
  hdr={t:gzip.decompress(z.read('raw_headers/release_28/headers/'+t+'.tsv.gz')).decode().rstrip('\r\n').split('\t') for t in ['specimen','exp_array','exp_seq']}
 with zipfile.ZipFile(a.qc) as z:
  rr=table(z.read('FILE_CHECKS.tsv'));lookup={r['key']:r for r in rr};req(len(rr)==len(lookup)==6322,'QC lookup count')
  for k,r in lookup.items():req(r['status']=='PASS' and all(r[x]==manifest[k][x].strip('"') for x in ('project','type','donor','size','etag')),'QC manifest mismatch')
  strata={tuple(x[k] for k in STRAT):x for x in json.loads(z.read('FEATURE_STRATA.json')) if x['subset']=='all'}
  req(len(strata)==6 and sum(x['groups'] for x in strata.values())==736,'strata mismatch')
  arrid=next(x['stratum_id'] for x in strata.values() if x['type']=='exp_array'); probes=set();rnas={x['stratum_id']:set() for x in strata.values() if x['type']=='exp_seq'}
  with z.open('FEATURE_CATALOG.tsv.gz') as f,gzip.GzipFile(fileobj=f) as gz,io.TextIOWrapper(gz,encoding='utf-8') as t:
   for r in csv.DictReader(t,delimiter='\t'):
    if r['groups_total']!=r['groups_unique_valid_normalized']:continue
    if r['stratum_id']==arrid:probes.add(r['literal_feature_id'])
    if r['stratum_id'] in rnas:rnas[r['stratum_id']].add(r['literal_feature_id'])
  common=set.intersection(*rnas.values());req(len(common)==47358 and len(probes)==47265,'feature base size mismatch')
 with zipfile.ZipFile(a.panels) as z:
  pgenes=C.defaultdict(set);pmaps=C.defaultdict(lambda:C.defaultdict(list))
  for name in ['PUBLIC_PANEL_GENES.tsv','PUBLIC_PANEL_PROBES.tsv','PANEL_COUNTS.tsv']:req(sha(z.read(name))==s['panels']['evidence_sha256'][name],'panel table SHA mismatch')
  for r in table(z.read('PUBLIC_PANEL_GENES.tsv')):
   k=r['panel'];g=r['human_ensembl_gene'];req(g not in pgenes[k],'duplicate panel gene');pgenes[k].add(g)
  for r in table(z.read('PUBLIC_PANEL_PROBES.tsv')):
   k=r['panel'];g=r['human_ensembl_gene'];p=r['probe_id'];req(p in probes and g in pgenes[k] and p not in pmaps[k][g],'invalid panel mapping');pmaps[k][g].append(p)
 req({k:len(v) for k,v in pgenes.items()}==s['panels']['panels']['panel_genes'] and pgenes[R00]==common,'panel counts or R00 mismatch')
 for k,m in pmaps.items():
  pp=[p for vv in m.values() for p in vv];req(set(m)==pgenes[k] and len(pp)==len(set(pp)),'ambiguous probe mapping')
 req(set(pmaps[A04])==pgenes[A04] and set(pmaps[H02])==pgenes[H02] and pgenes[A04]<=pgenes[H02]<=common and pgenes[R03]<=common,'panel subset mismatch')
 with zipfile.ZipFile(a.identity) as z:ident=json.loads(z.read('IDENTITY_ENDPOINT_EVIDENCE.json'))
 with zipfile.ZipFile(a.provenance) as z:pair=json.loads(z.read('PAIR_EVIDENCE.json'))
 return s,lookup,hdr,strata,probes,common,pgenes,pmaps,ident,pair

def read_cache(r,caches):
 hit=[p/r['key'] for p in caches if (p/r['key']).is_file()];req(bool(hit),'CACHE_OBJECT_MISSING')
 b=hit[0].read_bytes();req(len(b)==int(r['size']) and sha(b)==r['sha256'] and hashlib.md5(b).hexdigest()==r['etag'],'CACHE_OBJECT_HASH_MISMATCH');return b

def key(r,fields=KEYS):return tuple(r[k] for k in fields)
def verify_profiles(rr,strata,pair):
 req(len(rr)==736 and len({(r['project'],r['donor']) for r in rr})==610 and len({key(r) for r in rr})==736,'profile count/identity mismatch')
 req(dict(C.Counter(key(r,STRAT) for r in rr))=={k:x['groups'] for k,x in strata.items()},'profile stratum mismatch')
 by=C.defaultdict(set)
 for r in rr:by[(r['project'],r['donor'])].add(tuple(r[k] for k in ('vital_status','survival_raw','followup_raw','endpoint_flag','age_raw','submitted_donor')))
 req(all(len(v)==1 for v in by.values()),'donor clinical values inconsistent')
 pp=pair_candidates(rr);req(len(pp)==pair['shared_primary']==71,'pair count mismatch')
 return sorted(rr,key=key)

def specimens(lookup,hdr,caches):
 out={};n=0
 for r in lookup.values():
  if r['type']!='specimen' or r['project'] not in PROJECTS:continue
  lines=gzip.decompress(read_cache(r,caches)).decode().splitlines();req(len(lines)==int(r['rows']),'specimen rows mismatch');n+=1
  for line in lines:
   vals=line.split('\t');req(len(vals)==len(hdr),'specimen width mismatch');d=dict(zip(hdr,vals));k=(d['project_code'],d['icgc_specimen_id']);req(k not in out and d['project_code']==r['project'] and d['icgc_donor_id']==r['donor'],'specimen identity mismatch');out[k]=d
 return out,n

def candidate_rules(r):
 p=r['project'];st=r['specimen_type'];h=r['histology'];solid=st=='Primary tumour - solid tissue';primary=solid or st=='Primary tumour - other';out=[]
 if not primary:return out
 if p=='PACA-AU':
  out.append('AU_ALL_PRIMARY')
  if solid and h=='Pancreatic Ductal Adenocarcinoma':out.append('AU_PDAC_SOLID')
 if p=='PACA-CA':
  out.append('CA_ALL_PRIMARY')
  if solid:out.append('CA_PRIMARY_SOLID')
  if h=='8500/3':out.append('CA_8500_3_PRIMARY')
 if p=='OV-AU':
  out.append('OV_ALL_PRIMARY')
  if solid and h=='8441/3':
   out.append('OV_8441_3_SOLID')
   if r.get('grade')=='3':out.append('OV_8441_3_GRADE3_SOLID')
 return out

def endpoint(r):
 v=r['vital_status'].strip().lower();t=pos(r['survival_raw'] if v=='deceased' else r['followup_raw'] if v=='alive' else '');event=1 if v=='deceased' else 0 if v=='alive' else None
 clean=t is not None and event is not None and r['endpoint_flag'] in {'alive_positive','death_positive'}
 return t,event,clean

def pair_candidates(rr):
 by=C.defaultdict(lambda:C.defaultdict(list))
 for r in rr:
  if r['project']=='PACA-AU' and r['primary_label']:by[r['donor']][r['type']].append(r)
 out=[]
 for d,m in sorted(by.items()):
  if not all(m[t] for t in EXPR):continue
  same={(a['sample'],a['specimen']) for a in m['exp_array'] for b in m['exp_seq'] if (a['sample'],a['specimen'])==(b['sample'],b['specimen'])}
  if not same:continue
  aa=[x for x in m['exp_array'] if (x['sample'],x['specimen']) in same];bb=[x for x in m['exp_seq'] if (x['sample'],x['specimen']) in same];out.append((d,aa,bb,len(same)))
 return out

def ledger(rr):
 by=C.defaultdict(list)
 for r in rr:
  for c in candidate_rules(r):by[(c,r['type'],r['stratum'],r['donor'])].append(r)
 local=[];ag=C.defaultdict(C.Counter)
 for (c,t,s,d),v in sorted(by.items()):
  # No expression magnitudes or outcomes enter the sample selection rule.
  sel=v[0]['profile_id'] if len(v)==1 else ''; x=v[0];time,event,clean=endpoint(x)
  row={'cohort':c,'modality':t,'stratum':s,'donor':d,'candidate_profiles':len(v),'selected_if_unique':sel,'selection_flag':'UNIQUE_PROFILE' if sel else 'HOLD_MULTIPLE_PROFILES','profile_ids':'|'.join(z['profile_id'] for z in v),'endpoint_flag':x['endpoint_flag'],'candidate_time_days':time,'candidate_event':event,'clean_endpoint_candidate':int(clean),'timing_status':'UNRESOLVED_BASELINE_ORIGIN','specimen_interval_kinds':'|'.join(sorted({z['specimen_interval_kind'] for z in v}))};local.append(row)
  k=(c,t,s);a=ag[k];a['donors']+=1;a['profiles']+=len(v);a['unique_profile']+=bool(sel);a['ambiguous_profiles']+=not bool(sel);a['positive_time_known_event']+=time is not None and event is not None;a['clean_endpoint']+=clean;a['clean_deaths']+=clean and event==1;a['clean_censored']+=clean and event==0;a['unique_clean_endpoint']+=bool(sel) and clean;a['unique_clean_deaths']+=bool(sel) and clean and event==1;a['unique_clean_censored']+=bool(sel) and clean and event==0
 return local,[dict(cohort=c,modality=t,stratum=s,**n) for (c,t,s),n in sorted(ag.items())]

def pcsi_compare(rr,clinical):
 labels={r['assay_label']:r for r in clinical};req(len(labels)==len(clinical)==210,'PCSI labels mismatch');by=C.defaultdict(list)
 for r in rr:
  if r['project']=='PACA-CA' and r['type']=='exp_seq':by[r['submitted_donor']].append(r)
 local=[];count=C.Counter();diff=[];clean_diff=[]
 for lab,c in sorted(labels.items()):
  x=by.get(lab,[])
  if not x:count['unmatched']+=1;continue
  req(len({r['donor'] for r in x})==1,'PCSI ambiguous donor');r=x[0];ti,ei,clean=endpoint(r);v=c['cd_vital_status'].strip().lower();em=1 if v=='deceased' else 0 if v=='living' else None;tm=pos(c['cd_days_to_death']);both=ti is not None and ei is not None and tm is not None and em is not None
  eligible=both and clean;count['matched']+=1;count['both_source_positive_time_known_event']+=both;count['both_with_clean_icgc']+=eligible
  if both:
   d=abs(ti-tm);diff.append(d);count['event_agrees']+=ei==em;count['time_within_1_day']+=d<=1;count['event_and_time_agree']+=ei==em and d<=1
   if eligible:clean_diff.append(d);count['clean_event_disagrees']+=ei!=em;count['clean_time_disagrees_gt1']+=d>1
  local.append({'donor':r['donor'],'metagx_label':lab,'icgc_time_candidate':ti,'icgc_event_candidate':ei,'icgc_clean':int(clean),'metagx_days_to_death_raw':c['cd_days_to_death'],'metagx_vital_raw':c['cd_vital_status'],'metagx_time_candidate':tm,'metagx_event_candidate':em,'both_positive_time_known_event':int(both),'same_event_candidate':int(ei==em) if both else '', 'candidate_abs_days_difference':abs(ti-tm) if both else '', 'metagx_time_semantics':'HOLD_LIVING_FOLLOWUP_ORIGIN_UNCONFIRMED'})
 req(count['matched']==188,'PCSI match count changed')
 return local,dict(count,median_abs_days=statistics.median(diff) if diff else None,clean_median_abs_days=statistics.median(clean_diff) if clean_diff else None,warning='Descriptive candidate values. cd_days_to_death not established as censoring time for living patients; no E2/E4 endpoint lock.')

def scan_part(b,r,hdr,selected,groups):
 ix={k:i for i,k in enumerate(hdr)};kp=[ix.get(k) for k in RAWKEYS];vp=ix['normalized_read_count' if r['type']=='exp_seq' else 'normalized_expression_value'];gp=ix['gene_id'];pr=ix['project_code'];dp=ix['icgc_donor_id'];sp=ix['submitted_sample_id'];p=r['project'].encode();d=r['donor'].encode();prev=None;state=None;n=0
 with gzip.GzipFile(fileobj=io.BytesIO(b)) as f:
  for line in f:
   v=line.rstrip(b'\r\n').split(b'\t');n+=1
   req(len(v)==len(hdr) and v[pr]==p and v[dp]==d,'expression identity/width mismatch');q=tuple(v[i] if i is not None else b'' for i in kp)
   if q!=prev:
    k=(r['project'],r['type'],r['donor'])+tuple(x.decode() for x in q);req(k in groups,'unregistered expression profile');state=groups[k];prev=q
   req(v[sp]==state['submitted_sample'],'submitted sample mismatch');state['rows']+=1;g=v[gp]
   if g not in selected:continue
   req(g not in state['values'],'duplicate in frozen valid base');x=num(v[vp]);req(x is not None and (r['type']!='exp_seq' or x>=0),'invalid normalized expression in frozen base');state['values'][g]=v[vp]
 req(n==int(r['rows']),'expression row count mismatch');return n

def gene_row(vals,genes,mapping):
 return [repr(statistics.median(float(vals[p.encode()]) for p in mapping[g])) for g in genes]

def matrix_build(run,rr,lookup,hdr,strata,probes,common,pgenes,pmaps,caches,expected=(39793466,1237,736),expected_array=269):
 root=run/'LOCAL_MATRICES_INCOMPLETE';root.mkdir();bundles=C.defaultdict(list);by=C.defaultdict(list)
 for r in lookup.values():
  if r['type'] in EXPR:bundles[(r['project'],r['type'],r['donor'])].append(r)
 for r in rr:by[key(r)[:3]].append(r)
 req(set(by)==set(bundles),'expression bundle mismatch');out={};files={};nrows=0;nobjs=0;nprof=0;counts=C.Counter();order={'exp_array':sorted(probes),'exp_seq':sorted(common)};wanted={k:{g.encode() for g in v} for k,v in order.items()};gs={k:sorted(pgenes[k]) for k in (A04,H02)}
 def openout(label,columns):
  p=root/(label+'.tsv.gz');f=gzip.open(p,'xt',encoding='utf-8',newline='',compresslevel=3);f.write('profile_id\t'+'\t'.join(columns)+'\n');files[label]=(p,len(columns));out[label]=f
 try:
  for k,x in sorted(strata.items()):openout(x['stratum_id']+'_LITERAL_NORMALIZED',order[x['type']])
  for k in gs:openout('S003_'+k+'_MEDIAN_LOG2_PROBES',gs[k])
  for i,(k,parts) in enumerate(sorted(bundles.items()),1):
   mod=k[1];groups={key(r):{'values':{},'rows':0,'submitted_sample':r['submitted_sample'].encode()} for r in by[k]}
   for r in sorted(parts,key=lambda z:z['key']):nrows+=scan_part(read_cache(r,caches),r,hdr[mod],wanted[mod],groups);nobjs+=1
   for r in sorted(by[k],key=key):
    g=groups[key(r)];v=g['values'];req(g['rows']==r['rows'] and set(v)==wanted[mod],'profile row/base feature mismatch');label=r['stratum']+'_LITERAL_NORMALIZED';out[label].write(r['profile_id']+'\t'+'\t'.join(v[x.encode()].decode() for x in order[mod])+'\n');counts[label]+=1;nprof+=1
    if mod=='exp_array':
     for panel in gs:
      label='S003_'+panel+'_MEDIAN_LOG2_PROBES';out[label].write(r['profile_id']+'\t'+'\t'.join(gene_row(v,gs[panel],pmaps[panel]))+'\n');counts[label]+=1
   if i%50==0 or i==len(bundles):print('MATRIX_SCAN',i,'/',len(bundles),'profiles',nprof,flush=True)
 finally:
  for f in out.values():f.close()
 req((nrows,nobjs,nprof)==expected,'matrix source totals mismatch')
 for k,x in strata.items():req(counts[x['stratum_id']+'_LITERAL_NORMALIZED']==x['groups'],'matrix stratum row count mismatch')
 for panel in gs:req(counts['S003_'+panel+'_MEDIAN_LOG2_PROBES']==expected_array,'array matrix row count mismatch')
 return {'objects':nobjs,'source_rows':nrows,'profiles':nprof,'matrices':[{'name':label,'rows':counts[label],'features':n,'bytes':p.stat().st_size,'sha256':shafile(p)} for label,(p,n) in sorted(files.items())], 'RNA_value':'source normalized_read_count; preserved; no log transform','array_value':'source normalized_expression_value; preserved; A04/H02 median of mapped log2 probes','no_scaling_or_imputation':True,'all_panels_available_via_public_mapping_and_literal_bases':True}

def clinical_build(run,rr,lookup,hdr,caches,pcsi_file,ident):
 sp,n=specimens(lookup,hdr['specimen'],caches);req(n==461+317+93,'specimen object count mismatch')
 for r in rr:
  d=sp[(r['project'],r['specimen'])];req(d['icgc_donor_id']==r['donor'] and d['specimen_type']==r['specimen_type'] and d['tumour_histological_type']==r['histology'] and d['specimen_interval']==r['specimen_interval'],'specimen cross-check mismatch');r['grade']=d['tumour_grade'];r['grading_system']=d['tumour_grading_system']
 rows,report=ledger(rr);req(rows,'no candidate rows');tsv(run/'LOCAL_COHORT_CANDIDATES.tsv',list(rows[0]),rows)
 # Retain profile registry with raw metadata locally only; no outcome labels in matrices.
 dump(run/'LOCAL_PROFILES_WITH_GRADE.json',rr)
 pairlocal=[];pairs=C.Counter()
 for d,aa,bb,ns in pair_candidates(rr):
  x=aa[0];t,e,clean=endpoint(x);unique=ns==1 and len(aa)==len(bb)==1;pdac=all(z['histology']=='Pancreatic Ductal Adenocarcinoma' and z['specimen_type']=='Primary tumour - solid tissue' for z in aa+bb);pairs['shared_primary_donors']+=1;pairs['unique_profile_pair']+=unique;pairs['pdac_solid_donors']+=pdac;pairs['pdac_unique_profile_pair']+=pdac and unique;pairs['clean_endpoint']+=clean;pairs['clean_unique_pair']+=clean and unique;pairs['clean_pdac_unique_pair']+=clean and unique and pdac;pairs['clean_pair_deaths']+=clean and unique and e==1;pairs['clean_pair_censored']+=clean and unique and e==0
  pairlocal.append({'donor':d,'array_profiles':'|'.join(z['profile_id'] for z in aa),'rna_profiles':'|'.join(z['profile_id'] for z in bb),'shared_samples':ns,'unique_profile_pair':int(unique),'pdac_solid':int(pdac),'candidate_time_days':t,'candidate_event':e,'clean_endpoint':int(clean),'timing_status':'UNRESOLVED_BASELINE_ORIGIN'})
 req(pairs['shared_primary_donors']==71 and pairs['pdac_solid_donors']==58,'paired histology replay mismatch');tsv(run/'LOCAL_PAIRED_CANDIDATES.tsv',list(pairlocal[0]),pairlocal)
 # Count cross-stratum overlap explicitly; stratum-specific ledgers do not imply disjoint patients.
 glob=C.defaultdict(set)
 for r in rows:glob[(r['cohort'],r['donor'])].add(r['stratum'])
 overlaps={c:sum(len(v)>1 for (q,d),v in glob.items() if q==c) for c in RULES}
 unique_counts={c:len({d for q,d in glob if q==c}) for c in RULES}
 req(unique_counts['AU_PDAC_SOLID']==250 and unique_counts['CA_8500_3_PRIMARY']==108 and unique_counts['OV_8441_3_SOLID']==79 and unique_counts['OV_8441_3_GRADE3_SOLID']==64,'candidate cohort replay mismatch')
 dump(run/'COHORT_CANDIDATE_EVIDENCE.json',{'rules':RULES,'specimen_objects':n,'strata':report,'unique_donors_across_strata':unique_counts,'donors_in_multiple_strata':overlaps,'pairs':dict(pairs),'endpoint_definition':'ICGC candidate OS: deceased uses survival_time; alive uses last_followup; positive and known status; clean excludes previously flagged conflicts','sample_selection':'one profile only when unique within literal cohort and technical stratum; otherwise HOLD; no selection across strata','timing_lock':'HOLD: baseline origin and collection time unresolved','not_independence_or_eligibility_lock':True})
 # PCSI is a separate recoverable substep, not a dependency for matrices or other clinical evidence.
 p=next(x for x in ident['studies'] if x['study']=='PCSI');req(pcsi_file.is_file(),'PCSI_CLINICAL_EXPORT_MISSING');req(shafile(pcsi_file)==p['clinical_export_sha256'],'PCSI_CLINICAL_EXPORT_SHA_MISMATCH');local,pc=pcsi_compare(rr,table(pcsi_file.read_bytes()));tsv(run/'LOCAL_PCSI_ENDPOINT_CANDIDATES.tsv',list(local[0]),local);dump(run/'PCSI_ENDPOINT_CANDIDATE_EVIDENCE.json',pc)

def execute(a):
 a.output.mkdir(parents=True,exist_ok=True);run=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output));print('RUN_DIR:',run,flush=True)
 summary={'status':'HOLD','steps':{},'parent_sha256':{k:v[1] for k,v in PARENTS.items()},'script_sha256':shafile(P.Path(__file__)),'no_network':True,'no_modeling':True,'no_repository_writes':True,'endpoint_lock':'HOLD','independence_lock':'HOLD','feature_lock':'HOLD','orthology_lock':'HOLD'};errors=[]
 (run/'SCRIPT.py').write_bytes(P.Path(__file__).read_bytes())
 def fail(step,e):
  summary['steps'][step]='HOLD';msg=str(e);safe=msg if msg and len(msg)<100 and all(ch.isalnum() or ch in '_ -.' for ch in msg) and 'DO' not in msg else 'See LOCAL_ERRORS.txt';errors.append({'step':step,'type':type(e).__name__,'reason':safe});print(step,'HOLD',type(e).__name__,safe,flush=True)
  with (run/'LOCAL_ERRORS.txt').open('a',encoding='utf-8') as f:f.write(step+': '+repr(e)+'\n')
 try:
  s,lookup,hdr,strata,probes,common,pgenes,pmaps,ident,pair=load(a);summary['steps']['PARENTS']='PASS';print('PARENTS PASS',flush=True)
  pp=localfile(a.profiles,a.provenance,'LOCAL_PROFILE_EVIDENCE.json',PARENTS['provenance'][2]);req(pp.is_file(),'LOCAL_PROFILE_EVIDENCE_MISSING');req(shafile(pp)==s['lineage']['local_profiles_sha256'],'PROFILE_SHA_MISMATCH');rr=verify_profiles(json.loads(pp.read_bytes()),strata,pair);summary['local_profiles_sha256']=shafile(pp)
  for i,r in enumerate(rr,1):r['profile_id']='P%04d'%i;r['stratum']=strata[key(r,STRAT)]['stratum_id']
  tsv(run/'LOCAL_PROFILE_REGISTRY.tsv',['profile_id','stratum']+list(KEYS),[{k:r[k] for k in ['profile_id','stratum']+list(KEYS)} for r in rr]);summary['steps']['PROFILE_REGISTRY']='PASS';print('PROFILE_REGISTRY PASS',flush=True)
  try:
   pc=localfile(a.pcsi,a.identity,'LOCAL_CLINICAL/PCSI_clinical.tsv',PARENTS['identity'][2]);clinical_build(run,rr,lookup,hdr,a.cache,pc,ident);summary['steps']['CLINICAL_CANDIDATES']='PASS_EVIDENCE';summary['steps']['PCSI_CANDIDATES']='PASS_EVIDENCE';print('CLINICAL_AND_PCSI_CANDIDATES PASS_EVIDENCE',flush=True)
  except Exception as e:
   if (run/'COHORT_CANDIDATE_EVIDENCE.json').is_file():summary['steps']['CLINICAL_CANDIDATES']='PASS_EVIDENCE';fail('PCSI_CANDIDATES',e)
   else:fail('CLINICAL_CANDIDATES',e)
  if a.clinical_only:summary['steps']['EXPRESSION_BASES']='NOT_RUN_CLINICAL_ONLY'
  else:
   try:
    report=matrix_build(run,rr,lookup,hdr,strata,probes,common,pgenes,pmaps,a.cache);(run/'LOCAL_MATRICES_INCOMPLETE').rename(run/'LOCAL_MATRICES');dump(run/'MATRIX_EVIDENCE.json',report);summary['steps']['EXPRESSION_BASES']='PASS_EVIDENCE';print('EXPRESSION_BASES PASS_EVIDENCE',flush=True)
   except Exception as e:fail('EXPRESSION_BASES',e)
  summary['status']='PASS_HUMAN_PREPARATION_EVIDENCE_HOLD_SCIENTIFIC_LOCKS' if not errors and not a.clinical_only else 'PARTIAL_HUMAN_PREPARATION_EVIDENCE_HOLD_SCIENTIFIC_LOCKS'
 except Exception as e:fail('INPUTS',e)
 summary['errors']=len(errors);summary['evidence_sha256']={p.name:shafile(p) for p in run.glob('*_EVIDENCE.json')};dump(run/'SUMMARY.json',summary);dump(run/'ERRORS.json',errors)
 zp=run/(run.name+'_review.zip')
 with zipfile.ZipFile(zp,'x',compression=zipfile.ZIP_DEFLATED) as z:
  for name in ('SUMMARY.json','ERRORS.json','SCRIPT.py','COHORT_CANDIDATE_EVIDENCE.json','PCSI_ENDPOINT_CANDIDATE_EVIDENCE.json','MATRIX_EVIDENCE.json'):
   if (run/name).is_file():z.write(run/name,name)
 print('REVIEW_ZIP:',zp,flush=True);print('STATUS:',summary['status'],flush=True);return 2 if errors else 0

class Tests(unittest.TestCase):
 def sample(self,**kw):
  r={'project':'PACA-AU','type':'exp_array','donor':'D','sample':'S','specimen':'SP','analysis':'A','gene_model':'RefSeq','platform':'P','normalization':'N','assembly':'','histology':'Pancreatic Ductal Adenocarcinoma','specimen_type':'Primary tumour - solid tissue','primary_label':True,'profile_id':'P1','stratum':'S003','specimen_interval_kind':'missing','endpoint_flag':'death_positive','vital_status':'deceased','survival_raw':'100','followup_raw':'90'};r.update(kw);return r
 def test_candidate_literal(self):
  self.assertEqual(candidate_rules(self.sample()),['AU_ALL_PRIMARY','AU_PDAC_SOLID']);self.assertFalse(candidate_rules(self.sample(specimen_type='Cell line')));self.assertIn('CA_8500_3_PRIMARY',candidate_rules(self.sample(project='PACA-CA',histology='8500/3',specimen_type='Primary tumour - other')));self.assertNotIn('CA_PRIMARY_SOLID',candidate_rules(self.sample(project='PACA-CA',histology='8500/3',specimen_type='Primary tumour - other')))
 def test_grade(self):
  r=self.sample(project='OV-AU',histology='8441/3',grade='3');self.assertIn('OV_8441_3_GRADE3_SOLID',candidate_rules(r));self.assertNotIn('OV_8441_3_GRADE3_SOLID',candidate_rules(dict(r,grade='2')))
 def test_endpoint(self):
  self.assertEqual(endpoint(self.sample()),(100.,1,True));self.assertEqual(endpoint(self.sample(endpoint_flag='death_positive_followup_after_death')),(100.,1,False));self.assertEqual(endpoint(self.sample(vital_status='alive',followup_raw='10',endpoint_flag='alive_positive')),(10.,0,True));self.assertEqual(endpoint(self.sample(vital_status='unknown')),(None,None,False))
 def test_ambiguous_profile(self):
  a=self.sample();b=self.sample(profile_id='P2',analysis='B');rows,agg=ledger([a,b]);self.assertTrue(all(x['selection_flag']=='HOLD_MULTIPLE_PROFILES' for x in rows));self.assertTrue(all(x['unique_clean_endpoint']==0 for x in agg));rows,_=ledger([a]);self.assertTrue(all(x['selected_if_unique']=='P1' for x in rows));rows,_=ledger([dict(a,endpoint_flag='death_positive_followup_after_death')]);self.assertTrue(all(x['selected_if_unique']=='P1' for x in rows))
 def test_pairs(self):
  a=self.sample();b=self.sample(type='exp_seq');self.assertEqual(len(pair_candidates([a,b])),1);self.assertEqual(len(pair_candidates([a,dict(b,sample='X')])),0);self.assertEqual(len(pair_candidates([a,dict(b,primary_label=False)])),0)
 def test_median(self):self.assertEqual(gene_row({b'p1':b'3',b'p2':b'1',b'p3':b'7'},['G','H'],{'G':['p1','p2'],'H':['p3']}),['2.0','7.0'])
 def test_scan(self):
  h=['project_code','icgc_donor_id','submitted_sample_id','gene_id','normalized_read_count']+list(RAWKEYS);v=['PACA-AU','D','SUB','G','1','S','SP','A','RefSeq','P','N',''];k=('PACA-AU','exp_seq','D')+tuple(v[5:]);r={'project':'PACA-AU','type':'exp_seq','donor':'D','rows':'1'};groups={k:{'submitted_sample':b'SUB','rows':0,'values':{}}};b=gzip.compress(('\t'.join(v)+'\n').encode());self.assertEqual(scan_part(b,r,h,{b'G'},groups),1);self.assertEqual(groups[k]['values'],{b'G':b'1'});self.assertRaises(ValueError,scan_part,b,r,h,{b'G'},groups)
 def test_cache(self):
  with tempfile.TemporaryDirectory() as t:
   p=P.Path(t);b=b'abc';(p/'x').write_bytes(b);r={'key':'x','size':'3','sha256':sha(b),'etag':hashlib.md5(b).hexdigest()};self.assertEqual(read_cache(r,[p]),b);self.assertRaises(ValueError,read_cache,dict(r,sha256='bad'),[p])
 def test_matrix_integration(self):
  with tempfile.TemporaryDirectory() as td:
   root=P.Path(td);cache=root/'cache';cache.mkdir();run=root/'run';run.mkdir();lookup={}
   a=self.sample(rows=3,submitted_sample='SUB');b=self.sample(type='exp_seq',profile_id='P2',stratum='S005',rows=3,submitted_sample='SUB',assembly='GRCh37',gene_model='Ensembl')
   h={t:['project_code','icgc_donor_id','submitted_sample_id','gene_id',('normalized_read_count' if t=='exp_seq' else 'normalized_expression_value')]+list(RAWKEYS) for t in EXPR}
   for r,features in [(a,[('p1','3'),('p2','1'),('p3','7')]),(b,[('G','2'),('H','4'),('Z','0')])]:
    for i,part in enumerate([features[:1],features[1:]]):
     vals=[[r['project'],r['donor'],r['submitted_sample'],g,v]+[r[k] for k in KEYS[3:]] for g,v in part];raw=gzip.compress(('\n'.join('\t'.join(v) for v in vals)+'\n').encode());name=r['type']+str(i);(cache/name).write_bytes(raw);lookup[name]={'key':name,'type':r['type'],'project':r['project'],'donor':r['donor'],'size':str(len(raw)),'sha256':sha(raw),'etag':hashlib.md5(raw).hexdigest(),'rows':str(len(part))}
   strata={key(r,STRAT):{'stratum_id':r['stratum'],'type':r['type'],'groups':1} for r in (a,b)};pg={A04:{'G'},H02:{'G','H'}};pm={A04:{'G':['p1','p2']},H02:{'G':['p1','p2'],'H':['p3']}}
   res=matrix_build(run,[a,b],lookup,h,strata,{'p1','p2','p3'},{'G','H','Z'},pg,pm,[cache],expected=(6,4,2),expected_array=1)
   self.assertEqual(res['profiles'],2);self.assertEqual(len(res['matrices']),4);out=run/'LOCAL_MATRICES_INCOMPLETE';self.assertEqual(gzip.open(out/('S003_'+H02+'_MEDIAN_LOG2_PROBES.tsv.gz'),'rt').read(),'profile_id\tG\tH\nP1\t2.0\t7.0\n');self.assertEqual(gzip.open(out/'S005_LITERAL_NORMALIZED.tsv.gz','rt').read(),'profile_id\tG\tH\tZ\nP2\t2\t4\t0\n')
 def test_pcsi_positive(self):
  rr=[self.sample(project='PACA-CA',type='exp_seq',submitted_donor='L'+str(i),donor='D'+str(i)) for i in range(188)];labels=[{'assay_label':'L'+str(i),'cd_vital_status':'deceased' if i!=0 else 'living','cd_days_to_death':'100' if i!=0 else '110'} for i in range(210)];local,agg=pcsi_compare(rr,labels);self.assertEqual(len(local),188);self.assertEqual(agg['matched'],188);self.assertEqual(agg['event_agrees'],187);self.assertEqual(agg['clean_time_disagrees_gt1'],1)
 def test_pcsi(self):
  r=self.sample(project='PACA-CA',type='exp_seq',submitted_donor='L');labels=[{'assay_label':'L','cd_vital_status':'living','cd_days_to_death':'110'}]+[{'assay_label':'X'+str(i),'cd_vital_status':'','cd_days_to_death':''} for i in range(209)];self.assertRaises(ValueError,pcsi_compare,[r],labels)

def main():
 h=P.Path.home();ap=argparse.ArgumentParser(description=__doc__)
 for k,(name,_,root) in PARENTS.items():ap.add_argument('--'+k,type=P.Path,default=locate(name,root))
 ap.add_argument('--profiles',type=P.Path);ap.add_argument('--pcsi',type=P.Path);ap.add_argument('--cache',action='append',type=P.Path);ap.add_argument('--clinical-only',action='store_true');ap.add_argument('--output',type=P.Path,default=h/(PREFIX+'_RUNS'));ap.add_argument('--self-test',action='store_true');a=ap.parse_args();a.cache=a.cache or [h/'P6_ICGC_R28_CLINICAL_CROSSWALK_RUNS'/('CACHE_'+PARENTS['inventory'][1][:16]),h/'P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS'/('CACHE_'+PARENTS['inventory'][1][:16])]
 if a.self_test:
  r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
  if not r.wasSuccessful():return 1
  if all(getattr(a,k).is_file() for k in PARENTS):
   s,lookup,hdr,strata,probes,common,pgenes,pmaps,ident,pair=load(a);print('REAL_PARENT_AND_PANEL_TEST PASS',len(lookup),len(probes),len(common),len(pgenes))
  else:print('REAL_PARENT_TEST NOT_RUN: exact archives not located')
  return 0
 return execute(a)
if __name__=='__main__':sys.exit(main())
