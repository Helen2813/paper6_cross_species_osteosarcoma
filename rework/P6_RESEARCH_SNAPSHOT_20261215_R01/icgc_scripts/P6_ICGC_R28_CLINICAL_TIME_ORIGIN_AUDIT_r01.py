#!/usr/bin/env python3
"""Focused clinical time-origin and PCSI endpoint evidence audit, no models.
Read-only inputs. 191 optional public therapy objects (21,301 compressed bytes).
No inferred sample acquisition date, endpoint lock, or automatic exclusions.
"""
import argparse, collections as C, csv, datetime as dt, gzip, hashlib, io, json, math, pathlib as P, statistics as S, sys, tempfile, unittest, urllib.request, urllib.parse, zipfile, concurrent.futures
PREFIX='P6_ICGC_R28_CLINICAL_TIME_ORIGIN_AUDIT'
PARENTS={
 'inventory':('P6_ICGC_R28_FULL_INVENTORY_SCHEMA_20261213T042703Z_04ze0xss_review.zip','95a68d5a663f46ccc6e951c8b85f9ab63859fc6e77bd1ea07748fd4fb44c350e','P6_ICGC_R28_FULL_INVENTORY_RUNS'),
 'qc':('P6_ICGC_R28_FULL_EXPRESSION_QC_R02_REPAIR_20261213T150755Z_gpcyp0iy_review.zip','5cacc0d4535c4f05991a4541c4a5fc64d85951ce3e7d73fe27fa2eab598c14fd','P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS'),
 'provenance':('P6_ICGC_R28_ENDPOINT_PROVENANCE_GATE_20261213T152954Z_0hi0me4f_review.zip','a6fc03984e3f6984a4e580fd78aad87da186f088280e96a25222bd3b7de0490f','P6_ICGC_R28_ENDPOINT_PROVENANCE_RUNS'),
 'prep':('P6_ICGC_R28_HUMAN_COHORT_MATRIX_PREP_20261213T231914Z_zwsgoh4m_review.zip','2cd7b90b2d1a4ab9bc8ecc1b5d361a7a68a9be72a8ac0151220f58576dad3cec','P6_ICGC_R28_HUMAN_COHORT_MATRIX_PREP_RUNS'),
 'identity':('P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE_20261213T170319Z_5re7tzm8_review.zip','a57c1a2f3b5b161835767090c1425b9c2372cd949cd09140364e0f824cb30794','P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE_RUNS'),
 'heldout':('P6_ICGC_R28_PAIRED_HELDOUT_VALIDATION_20261213T235434Z_iw_fzema_review.zip','a99de4ff831501a4b60a1dd2a7a8b970fdbddd687020b0eb99a59dd25bbf059b','P6_ICGC_R28_PAIRED_HELDOUT_VALIDATION_RUNS')}
PROJECTS={'PACA-AU','PACA-CA','OV-AU'}; CLIN=('donor','specimen','sample'); KEYS=('project','type','donor','sample','specimen','analysis','gene_model','platform','normalization','assembly'); STRAT=('project','type','platform','gene_model','normalization','assembly')
SOURCE='https://object.genomeinformatics.org/icgc25k-open/'
# Documentary anchors distinguish legacy definitions and newer ARGO.
DOCUMENTARY={'legacy_field_descriptions':'https://docs.cancergenomicscloud.org/docs/icgc-metadata','metagx_vignette':'https://bioconductor.posit.co/packages/3.20/data/experiment/vignettes/MetaGxPancreas/inst/doc/MetaGxPancreas.html','pcosp_publication':'https://pubmed.ncbi.nlm.nih.gov/31070984/','pcosp_code_repository':'https://github.com/bhklab/PDACsurv','metagx_generic_survival_code':'https://rdrr.io/github/bhklab/MetaGx/src/R/subtypeSurvival.R','pcsi_ega':'https://www.ega-archive.org/studies/EGAS00001000395','ov_au_publication':'https://pubmed.ncbi.nlm.nih.gov/26017449/','argo_not_legacy':'https://docs.icgc-argo.org/dictionary/'}
def req(ok,code):
 if not ok: raise ValueError(code)
def sha(b):return hashlib.sha256(b).hexdigest()
def hashfile(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
def table(b):
 r=csv.DictReader(io.StringIO(b.decode('utf-8-sig')),delimiter='\t');req(r.fieldnames and len(r.fieldnames)==len(set(r.fieldnames)),'TSV_HEADER');rows=list(r);req(all(None not in x and None not in x.values() for x in rows),'TSV_WIDTH');return rows
def locate(spec):
 n,h,d=spec; home=P.Path.home(); opts=[home/'Downloads'/n]+sorted((home/d).glob('*/'+n));return next((p for p in opts if p.is_file() and hashfile(p)==h),opts[0])
def local(a,k,rel,h=None):
 p=getattr(a,k); n,_,d=PARENTS[k];opts=[p.parent/rel,P.Path.home()/d/n.removesuffix('_review.zip')/rel]+sorted((P.Path.home()/d).glob('*/'+rel));return next((x for x in opts if x.is_file() and (h is None or hashfile(x)==h)),opts[0])
def checked_zip(p,h):
 req(p.is_file() and hashfile(p)==h,'PARENT_HASH_OR_MISSING');z=zipfile.ZipFile(p);req(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'PARENT_ZIP');s=json.loads(z.read('SUMMARY.json'))
 for n,v in s.get('evidence_sha256',{}).items():req(sha(z.read(n))==v,'PARENT_EVIDENCE_SHA')
 return z,s
def load(a):
 summaries={}; zz={}
 try:
  for k,v in PARENTS.items():zz[k],summaries[k]=checked_zip(getattr(a,k),v[1])
  req(summaries['heldout']['status']=='PASS_HELDOUT_MOLECULAR_EVIDENCE_HOLD_SURVIVAL_LOCKS' and summaries['prep']['status']=='PASS_HUMAN_PREPARATION_EVIDENCE_HOLD_SCIENTIFIC_LOCKS','PARENT_STATUS')
  req(summaries['heldout']['parent_sha256']['prep']==PARENTS['prep'][1] and summaries['prep']['parent_sha256']['identity']==PARENTS['identity'][1],'PARENT_LINEAGE')
  inv=table(gzip.decompress(zz['inventory'].read('OBJECT_MANIFEST.tsv.gz')));manifest={r['key']:r for r in inv};req(len(inv)==len(manifest)==29464,'MANIFEST_COUNT')
  headers={k:gzip.decompress(zz['inventory'].read('raw_headers/release_28/headers/'+k+'.tsv.gz')).decode().strip('\r\n').split('\t') for k in CLIN+('donor_therapy',)}
  checks=table(zz['qc'].read('FILE_CHECKS.tsv'));req(len(checks)==6322 and len({r['key'] for r in checks})==6322,'QC_COUNT')
  for r in checks:req(r['status']=='PASS' and all(r[x]==manifest[r['key']][x].strip('"') for x in ['project','donor','type','size','etag']),'MANIFEST_BINDING')
  therapy=[r for r in inv if r['type']=='donor_therapy' and r['project'] in PROJECTS];req(len(therapy)==191 and sum(int(r['size']) for r in therapy)==21301 and all(r['project']=='PACA-CA' for r in therapy),'THERAPY_MANIFEST')
  ci=[r for r in checks if r['project'] in PROJECTS and r['type'] in CLIN];req(len(ci)==2613,'CLINICAL_MANIFEST')
  ident=json.loads(zz['identity'].read('IDENTITY_ENDPOINT_EVIDENCE.json'))
  prior=json.loads(zz['prep'].read('COHORT_CANDIDATE_EVIDENCE.json'))
  strata={tuple(x[k] for k in STRAT):x['stratum_id'] for x in json.loads(zz['qc'].read('FEATURE_STRATA.json')) if x['subset']=='all'};req(len(strata)==6,'STRATA')
  return summaries,headers,ci,therapy,ident,prior,strata
 finally:
  for z in zz.values():z.close()
def parse_payload(b,r,h,require_sha=True):
 req(len(b)==int(r['size']) and hashlib.md5(b).hexdigest()==r['etag'].strip('"'),'OBJECT_SIZE_ETAG')
 if require_sha:req(sha(b)==r['sha256'],'OBJECT_SHA')
 lines=gzip.decompress(b).decode('utf-8').splitlines()
 if require_sha:req(len(lines)==int(r['rows']),'OBJECT_ROWS')
 out=[]
 for line in lines:
  v=line.split('\t');req(len(v)==len(h),'OBJECT_WIDTH');d=dict(zip(h,v));req(d['project_code']==r['project'] and d['icgc_donor_id']==r['donor'],'OBJECT_DONOR');out.append(d)
 return out
def cache_read(r,roots):
 for p in roots:
  f=p/r['key']
  if f.is_file():return f.read_bytes()
 raise ValueError('LOCAL_CACHE_MISSING')
def read_clinical(ci,h,roots):
 out={k:{} for k in CLIN};key={'donor':'icgc_donor_id','specimen':'icgc_specimen_id','sample':'icgc_sample_id'}
 for r in ci:
  t=r['type']
  for d in parse_payload(cache_read(r,roots),r,h[t]):
   k=(d['project_code'],d[key[t]]);req(k not in out[t],'CLIN_DUPLICATE_KEY');out[t][k]=d
 req(len(out['donor'])==871,'CLIN_DONORS')
 return out
def number(x):
 try:
  y=float(x);return y if math.isfinite(y) else None
 except (ValueError,TypeError):return None
def pos(x):
 y=number(x);return y if y is not None and y>0 else None
def kind(x):
 y=number(x)
 if y is not None:return 'negative' if y<0 else 'zero' if y==0 else 'positive'
 return 'missing' if str(x).strip().lower() in {'','na','n/a','null','nan','unknown','not available','not applicable','-'} else 'other_nonnumeric'
def ep(r):
 v=r['vital_status'].strip().lower();e=1 if v=='deceased' else 0 if v=='alive' else None;t=pos(r['survival_raw'] if e==1 else r['followup_raw'] if e==0 else '')
 return t,e,t is not None and e is not None and r['endpoint_flag'] in {'alive_positive','death_positive'}
def rules(r):
 p=r['project'];st=r['specimen_type'];h=r['histology'];solid=st=='Primary tumour - solid tissue';out=[]
 if st not in {'Primary tumour - solid tissue','Primary tumour - other'}:return out
 if p=='PACA-AU':
  out=['AU_ALL_PRIMARY'];out+=['AU_PDAC_SOLID'] if solid and h=='Pancreatic Ductal Adenocarcinoma' else []
 if p=='PACA-CA':out=['CA_ALL_PRIMARY']+(['CA_PRIMARY_SOLID'] if solid else [])+(['CA_8500_3_PRIMARY'] if h=='8500/3' else [])
 if p=='OV-AU':
  out=['OV_ALL_PRIMARY']
  if solid and h=='8441/3':out+=['OV_8441_3_SOLID']+(['OV_8441_3_GRADE3_SOLID'] if r.get('grade')=='3' else [])
 return out
def enrich(rr,idx,strata):
 req(len(rr)==736 and len({tuple(r[k] for k in KEYS) for r in rr})==736,'PROFILE_COUNT');req(len({(r['project'],r['donor']) for r in rr})==610,'PROFILE_DONORS')
 for r in rr:
  p=r['project'];d=idx['donor'][p,r['donor']];s=idx['specimen'][p,r['specimen']];a=idx['sample'][p,r['sample']]
  req(s['icgc_donor_id']==a['icgc_donor_id']==r['donor'] and a['icgc_specimen_id']==r['specimen'] and d['submitted_donor_id']==s['submitted_donor_id']==a['submitted_donor_id']==r['submitted_donor'] and a['submitted_sample_id']==r['submitted_sample'],'PROFILE_CHAIN')
  for x,y in [('vital_status','donor_vital_status'),('survival_raw','donor_survival_time'),('followup_raw','donor_interval_of_last_followup'),('age_raw','donor_age_at_diagnosis')]:req(r[x]==d[y],'PROFILE_DONOR_VALUE')
  for x,y in [('specimen_type','specimen_type'),('histology','tumour_histological_type'),('specimen_interval','specimen_interval'),('treatment','specimen_donor_treatment_type')]:req(r[x]==s[y],'PROFILE_SPECIMEN_VALUE')
  req(r['analyzed_sample_interval']==a['analyzed_sample_interval'],'PROFILE_SAMPLE_INTERVAL');r['grade']=s['tumour_grade'];r['stratum']=strata[tuple(r[k] for k in STRAT)];r['enrollment_age']=d['donor_age_at_enrollment'];r['last_followup_age']=d['donor_age_at_last_followup']
 return rr
def summarize_group(rr):
 count=C.Counter();age_diff=[];outcomes=[]
 for r in rr:
  t,e,clean=ep(r);count['profiles']+=1;count['primary_solid']+=r['specimen_type']=='Primary tumour - solid tissue';count['clean_os_candidate']+=clean
  for name in ('specimen_interval','analyzed_sample_interval'):count[name+'_'+kind(r[name])]+=1
  for name in ('age_raw','enrollment_age','last_followup_age'):count[name+'_numeric']+=number(r[name]) is not None
  a,b=number(r['age_raw']),number(r['enrollment_age'])
  if a is not None and b is not None:age_diff.append(b-a)
  # Treatment text is retained locally; public report counts only controlled categories.
  tr=r['treatment'].strip().lower();count['treatment_missing']+=tr in {'','na','unknown','not applicable','not available','n/a'};count['treatment_explicit_none']+=tr in {'no treatment','none','untreated','no prior treatment','no'}
  if clean:outcomes.append((t,e))
 # These are scenario feasibility counts, never inferred patient collection dates.
 scenarios=[{'hypothetical_fixed_days_after_diagnosis':d,'n_time_gt_offset':sum(t>d for t,e in outcomes),'events_remaining':sum(t>d and e==1 for t,e in outcomes),'censored_remaining':sum(t>d and e==0 for t,e in outcomes),'events_at_or_before_offset':sum(t<=d and e==1 for t,e in outcomes),'censored_at_or_before_offset':sum(t<=d and e==0 for t,e in outcomes)} for d in (0,14,30,60,90,180)]
 count['unique_donors']=len({(r['project'],r['donor']) for r in rr});return {'counts':dict(count),'age_enrollment_minus_diagnosis':{'n':len(age_diff),'equal_reported_years':sum(x==0 for x in age_diff),'positive_difference':sum(x>0 for x in age_diff),'negative_difference':sum(x<0 for x in age_diff)},'hypothetical_fixed_landmarks':scenarios,'warning':'Ages in reported years are coarse; equal ages do not establish day-zero sampling. specimen_interval is not assumed to be diagnosis-to-sample. Landmark counts are feasibility scenarios, not eligibility or endpoint adjudication.'}
def clinical_groups(rr,prior):
 groups=C.defaultdict(list)
 for r in rr:
  for c in rules(r):groups[c,r['type'],r['stratum'],r['donor']].append(r)
 unique=C.defaultdict(list);agg=C.defaultdict(C.Counter)
 for (c,t,s,d),v in groups.items():
  k=(c,t,s);agg[k]['donors']+=1;agg[k]['profiles']+=len(v);agg[k]['unique_profile']+=len(v)==1;agg[k]['unique_clean_endpoint']+=len(v)==1 and ep(v[0])[2]
  if len(v)==1:unique[k].append(v[0])
 expected={(r['cohort'],r['modality'],r['stratum']):r for r in prior['strata']};req(set(expected)==set(agg),'CANDIDATE_GROUPS')
 for k,v in agg.items():req(all(v[x]==expected[k].get(x,0) for x in ['donors','profiles','unique_profile','unique_clean_endpoint']),'CANDIDATE_REPLAY')
 return [{'cohort':k[0],'modality':k[1],'stratum':k[2],'prior_counts':dict(agg[k]),**summarize_group(unique[k])} for k in sorted(agg)]
def pcsi(rr,cl):
 idx=C.defaultdict(list)
 for r in rr:
  if r['project']=='PACA-CA' and r['type']=='exp_seq':idx[r['submitted_donor']].append(r)
 req(len(cl)==210 and len({r['assay_label'] for r in cl})==210,'PCSI_ROWS');counts=C.Counter();groups=C.defaultdict(list);detail=[]
 for c in cl:
  vv=idx.get(c['assay_label'],[])
  if not vv:counts['unmatched']+=1;continue
  req(len({r['donor'] for r in vv})==1 and len({ep(r) for r in vv})==1,'PCSI_DONOR_CONFLICT');r=vv[0];ti,ei,clean=ep(r);v=c['cd_vital_status'].strip().lower();em=1 if v=='deceased' else 0 if v=='living' else None;tm=pos(c['cd_days_to_death']);counts['matched']+=1
  counts['both_positive_known']+=ti is not None and tm is not None and ei is not None and em is not None
  k=(str(ei),str(em),'clean' if clean else 'flagged');groups[k].append((ti,tm));detail.append({'icgc_donor':r['donor'],'metagx_label':c['assay_label'],'icgc_time':ti,'icgc_event':ei,'icgc_clean':clean,'metagx_time_candidate':tm,'metagx_event_candidate':em})
 req(counts['matched']==188 and counts['both_positive_known']==120,'PCSI_REPLAY')
 rows=[]
 for k,v in sorted(groups.items()):
  diff=[b-a for a,b in v if a is not None and b is not None];rows.append({'icgc_event':k[0],'metagx_event':k[1],'icgc_endpoint_flag':k[2],'matched_records':len(v),'both_time_positive':len(diff),'metagx_time_positive':sum(b is not None for a,b in v),'signed_difference_metagx_minus_icgc_median':S.median(diff) if diff else None,'within_1day':sum(abs(x)<=1 for x in diff),'metagx_more_than_1day_later':sum(x>1 for x in diff),'metagx_more_than_1day_earlier':sum(x< -1 for x in diff)})
 return {'counts':dict(counts),'by_source_status':rows,'warning':'Literal days_to_death used as candidate only. Generic MetaGx code treats this as survival duration with vital_status, but PCSI-specific censoring and time zero are unresolved. No replacement or correction based on closeness.'},detail

def acquire_therapy(r,h,cache,offline):
 p=cache/r['key'];n=int(r['size']);req(0<n<1048576,'THERAPY_SIZE_CAP');b=None
 if p.is_file():b=p.read_bytes()
 elif not offline:
  url=SOURCE+urllib.parse.quote(r['key'],safe='/');request=urllib.request.Request(url,headers={'User-Agent':'P6-ICGC-Source-Audit/1.0'})
  with urllib.request.urlopen(request,timeout=30) as f:b=f.read(n+1)
 else:raise ValueError('OFFLINE_THERAPY_NOT_CACHED')
 rows=parse_payload(b,r,h,False)
 if not p.is_file():
  p.parent.mkdir(parents=True,exist_ok=True)
  try:
   with p.open('xb') as f:f.write(b)
  except FileExistsError:req(p.read_bytes()==b,'THERAPY_CACHE_RACE')
 return r['donor'],rows,sha(b)
def therapy_audit(therapy,h,cache,offline,rr,idx):
 results={};fail=C.Counter();checks=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
  jobs={pool.submit(acquire_therapy,r,h,cache,offline):r for r in therapy}
  for f in concurrent.futures.as_completed(jobs):
   r=jobs[f]
   try:
    d,rows,sh=f.result();req(all(x['submitted_donor_id']==idx['donor']['PACA-CA',d]['submitted_donor_id'] for x in rows),'THERAPY_SUBMITTED_DONOR');req(d not in results,'THERAPY_DONOR_DUPLICATE');results[d]=rows;checks.append({'key':r['key'],'sha256':sh,'size':r['size'],'etag':r['etag']})
   except Exception as e:fail[type(e).__name__+(':'+str(e) if isinstance(e,ValueError) and str(e).isupper() and len(str(e))<80 else '')]+=1
 by={r['donor'] for r in rr if r['project']=='PACA-CA'};summary=[]
 for label,ds in [('all_therapy_inventory',{r['donor'] for r in therapy}),('PACA_CA_expression',by),('PACA_CA_8500_3_primary',{r['donor'] for r in rr if 'CA_8500_3_PRIMARY' in rules(r)})]:
  c=C.Counter();c['donors']=len(ds);c['verified_therapy_objects']=len(ds&set(results))
  for d in ds&set(results):
   rows=results[d];c['multiple_therapy_rows']+=len(rows)>1;c['therapy_rows']+=len(rows)
   for field in ('first_therapy_start_interval','second_therapy_start_interval'):
    kk={kind(r[field]) for r in rows};c[field+'_any_numeric']+=bool(kk&{'positive','negative','zero'});c[field+'_any_positive']+='positive' in kk;c[field+'_any_zero']+='zero' in kk;c[field+'_any_negative']+='negative' in kk
  summary.append({'population':label,**dict(c)})
 return {'expected_objects':len(therapy),'verified_objects':len(results),'failure_counts':dict(fail),'populations':summary,'warning':'Therapy initiation is not specimen acquisition. No therapy interval is treated as entry time; these are source evidence/coverage counts only.'},checks

class Tests(unittest.TestCase):
 def test_endpoint(self):
  self.assertEqual(ep({'vital_status':'alive','survival_raw':'20','followup_raw':'100','endpoint_flag':'alive_positive'}),(100.,0,True))
  self.assertEqual(ep({'vital_status':'deceased','survival_raw':'20','followup_raw':'100','endpoint_flag':'death_positive_followup_after_death'}),(20.,1,False))
 def test_kind(self):self.assertEqual([kind(x) for x in ['', 'NA','0','-2','5','bad','nan']],['missing','missing','zero','negative','positive','other_nonnumeric','missing'])
 def test_rule(self):
  r={'project':'PACA-CA','specimen_type':'Primary tumour - other','histology':'8500/3'};self.assertEqual(rules(r),['CA_ALL_PRIMARY','CA_8500_3_PRIMARY']);r['specimen_type']='Cell line';self.assertEqual(rules(r),[])
 def test_payload(self):
  h=['project_code','icgc_donor_id','a'];b=gzip.compress(b'PACA-CA\tD\t5\n');r={'project':'PACA-CA','donor':'D','size':len(b),'etag':hashlib.md5(b).hexdigest(),'sha256':sha(b),'rows':'1'};self.assertEqual(parse_payload(b,r,h)[0]['a'],'5');self.assertRaises(ValueError,parse_payload,b,dict(r,donor='X'),h);self.assertRaises(ValueError,parse_payload,b,dict(r,sha256='bad'),h)
 def test_landmarks(self):
  a={'project':'PACA-AU','donor':'D','specimen_type':'Primary tumour - solid tissue','specimen_interval':'0','analyzed_sample_interval':'','age_raw':'50','enrollment_age':'50','last_followup_age':'51','treatment':'','vital_status':'deceased','survival_raw':'30','followup_raw':'20','endpoint_flag':'death_positive'};q=summarize_group([a]);self.assertEqual(q['hypothetical_fixed_landmarks'][2]['events_at_or_before_offset'],1);self.assertEqual(q['age_enrollment_minus_diagnosis']['equal_reported_years'],1)
 def test_therapy_offline(self):
  with tempfile.TemporaryDirectory() as td:
   root=P.Path(td);p=root/'x';b=gzip.compress(b'PACA-CA\tD\n');p.write_bytes(b);r={'key':'x','project':'PACA-CA','donor':'D','size':len(b),'etag':hashlib.md5(b).hexdigest()};self.assertEqual(acquire_therapy(r,['project_code','icgc_donor_id'],root,True)[0],'D');self.assertRaises(ValueError,acquire_therapy,dict(r,key='y'),['project_code','icgc_donor_id'],root,True)
 def test_duplicate_candidates(self):
  r={'project':'PACA-AU','type':'exp_array','stratum':'S003','donor':'D','specimen_type':'Primary tumour - solid tissue','histology':'PDAC_OTHER'};prior={'strata':[{'cohort':'AU_ALL_PRIMARY','modality':'exp_array','stratum':'S003','donors':1,'profiles':2,'unique_profile':0,'unique_clean_endpoint':0}]};q=clinical_groups([r,r],prior);self.assertEqual(q[0]['counts']['unique_donors'],0)

 def test_pcsi_signed_and_status(self):
  rr=[];cl=[]
  for i in range(210):
   lab='L'+str(i);m='deceased' if i<119 else 'living' if i==119 else '';cl.append({'assay_label':lab,'cd_vital_status':m,'cd_days_to_death':'120' if i<120 else ''})
   if i<188:rr.append({'project':'PACA-CA','type':'exp_seq','submitted_donor':lab,'donor':'D'+str(i),'vital_status':'deceased','survival_raw':'100','followup_raw':'90','endpoint_flag':'death_positive'})
  q,_=pcsi(rr,cl);self.assertEqual(q['counts']['both_positive_known'],120);self.assertEqual(q['counts']['unmatched'],22);self.assertEqual(next(v for v in q['by_source_status'] if v['metagx_event']=='0')['signed_difference_metagx_minus_icgc_median'],20.)
 def test_unique_clean_replay(self):
  r={'project':'OV-AU','type':'exp_seq','stratum':'S001','donor':'D','specimen_type':'Primary tumour - solid tissue','histology':'8441/3','grade':'3','specimen_interval':'0','analyzed_sample_interval':'0','age_raw':'50','enrollment_age':'50','last_followup_age':'51','treatment':'none','vital_status':'alive','survival_raw':'','followup_raw':'100','endpoint_flag':'alive_positive'};prior={'strata':[{'cohort':c,'modality':'exp_seq','stratum':'S001','donors':1,'profiles':1,'unique_profile':1,'unique_clean_endpoint':1} for c in rules(r)]};q=clinical_groups([r],prior);self.assertEqual(len(q),3);self.assertTrue(all(x['hypothetical_fixed_landmarks'][-1]['n_time_gt_offset']==0 for x in q));self.assertTrue(all(x['counts']['unique_donors']==1 for x in q))

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 for k,v in PARENTS.items():ap.add_argument('--'+k,type=P.Path,default=locate(v))
 ap.add_argument('--profiles',type=P.Path);ap.add_argument('--pcsi-file',type=P.Path);ap.add_argument('--cache',type=P.Path,action='append');ap.add_argument('--offline',action='store_true');ap.add_argument('--output',type=P.Path,default=P.Path.home()/(PREFIX+'_RUNS'));ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
 if a.self_test:
  r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));
  if not r.wasSuccessful():return 1
  if all(getattr(a,k).is_file() for k in PARENTS):load(a);print('REAL_PARENT_MANIFESTS PASS')
  else:print('REAL_PARENT_MANIFESTS NOT_RUN')
  return 0
 a.output.mkdir(parents=True,exist_ok=True);run=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output));print('RUN_DIR:',run,flush=True)
 st={'status':'HOLD','endpoint_lock':'HOLD','orthology_lock':'HOLD','independence_lock':'HOLD','no_modeling':True,'no_repository_writes':True,'parent_sha256':{k:v[1] for k,v in PARENTS.items()},'script_sha256':hashfile(P.Path(__file__)),'steps':{},'sources':DOCUMENTARY};errors=[];(run/'SCRIPT.py').write_bytes(P.Path(__file__).read_bytes())
 def step(k,fn):
  try:
   x=fn();st['steps'][k]='PASS_EVIDENCE';print(k,'PASS_EVIDENCE',flush=True);return x
  except Exception as e:
   st['steps'][k]='HOLD';errors.append({'step':k,'type':type(e).__name__,'code':str(e) if isinstance(e,ValueError) and str(e).isupper() and len(str(e))<100 else 'SEE_LOCAL_ERRORS'});print(k,'HOLD',errors[-1]['code'],flush=True)
   with (run/'LOCAL_ERRORS.txt').open('a') as f:f.write(k+': '+repr(e)+'\n')
   return None
 data=step('PARENTS',lambda:load(a))
 if data:
  ss,h,ci,therapy,ident,prior,strata=data
  roots=a.cache or [P.Path.home()/d/('CACHE_'+PARENTS['inventory'][1][:16]) for d in ('P6_ICGC_R28_CLINICAL_CROSSWALK_RUNS','P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS')]
  def read_profiles():
   p=a.profiles or local(a,'provenance','LOCAL_PROFILE_EVIDENCE.json',ss['prep']['local_profiles_sha256']);req(p.is_file() and hashfile(p)==ss['prep']['local_profiles_sha256'],'PROFILE_SOURCE_HASH');return json.loads(p.read_bytes())
  rr=step('PROFILE_SOURCE',read_profiles);idx=step('CLINICAL_RAW_RECHECK',lambda:read_clinical(ci,h,roots))
  if rr is not None and idx is not None:
   rr=step('PROFILE_CROSSWALK',lambda:enrich(rr,idx,strata))
   if rr is not None:
    def timings():
     q=clinical_groups(rr,prior);dump(run/'TIME_ORIGIN_EVIDENCE.json',q)
    step('TIME_ORIGIN_CANDIDATES',timings)
    def therapy_run():
     q,checks=therapy_audit(therapy,h['donor_therapy'],a.output/'PUBLIC_THERAPY_CACHE',a.offline,rr,idx);dump(run/'THERAPY_EVIDENCE.json',q);dump(run/'LOCAL_THERAPY_OBJECT_CHECKS.json',checks);req(q['verified_objects']==q['expected_objects'],'THERAPY_INCOMPLETE')
    step('THERAPY_SOURCE',therapy_run)
    def pcsi_run():
     p0=next(x for x in ident['studies'] if x['study']=='PCSI');p=a.pcsi_file or local(a,'identity','LOCAL_CLINICAL/PCSI_clinical.tsv',p0['clinical_export_sha256']);req(p.is_file() and hashfile(p)==p0['clinical_export_sha256'],'PCSI_SOURCE_HASH');q,detail=pcsi(rr,table(p.read_bytes()));dump(run/'PCSI_STATUS_STRATIFIED_EVIDENCE.json',q);dump(run/'LOCAL_PCSI_STATUS_STRATIFIED.json',detail)
    step('PCSI_STATUS_STRATIFIED',pcsi_run)
  # Always preserve the literature limitations; sources are links, not locally captured content.
  dump(run/'DOCUMENTARY_LIMITATIONS.json',{'links':DOCUMENTARY,'legacy_diagnosis_OS':'documented definitions, not independently proven collection dates','specimen_interval':'between specimen acquisitions; not diagnosis-to-sample','enrollment_age':'first specimen age in years; cannot establish exact interval','PCSI':'generic code usage is supportive, not PCSI-specific adjudication','therapy':'additional source; no sample time inference','next_gate':'If no patient-level diagnosis-to-sample or surgery-origin survival is recoverable, keep diagnosis-origin baseline assumptions explicitly sensitivity-only and seek original source/author documentation. No automatic unlock.'})
 st['status']='PASS_TIME_ORIGIN_EVIDENCE_HOLD_SCIENTIFIC_LOCKS' if not errors else 'PARTIAL_TIME_ORIGIN_EVIDENCE_HOLD_SCIENTIFIC_LOCKS';st['errors']=len(errors);names=['TIME_ORIGIN_EVIDENCE.json','THERAPY_EVIDENCE.json','PCSI_STATUS_STRATIFIED_EVIDENCE.json','DOCUMENTARY_LIMITATIONS.json'];st['evidence_sha256']={n:hashfile(run/n) for n in names if (run/n).is_file()};dump(run/'SUMMARY.json',st);dump(run/'ERRORS.json',errors)
 zpath=run/(run.name+'_review.zip')
 with zipfile.ZipFile(zpath,'x',compression=zipfile.ZIP_DEFLATED) as z:
  for n in ['SCRIPT.py','SUMMARY.json','ERRORS.json']+names:
   if (run/n).is_file():z.write(run/n,n)
 print('REVIEW_ZIP:',zpath,flush=True);print('STATUS:',st['status'],flush=True);return 2 if errors else 0
if __name__=='__main__':sys.exit(main())
