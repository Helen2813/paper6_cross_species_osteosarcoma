#!/usr/bin/env python3
"""Read-only source evidence audit. No cohort eligibility lock, no modeling, no network."""
import argparse, collections as C, csv, datetime as dt, gzip, hashlib, io, json, math, pathlib as P, re, sys, tempfile, unittest, zipfile
PREFIX='P6_ICGC_R28_ENDPOINT_PROVENANCE_GATE'
R02='P6_ICGC_R28_FULL_EXPRESSION_QC_R02_REPAIR_20261213T150755Z_gpcyp0iy_review.zip'
R02_SHA='5cacc0d4535c4f05991a4541c4a5fc64d85951ce3e7d73fe27fa2eab598c14fd'
INV='P6_ICGC_R28_FULL_INVENTORY_SCHEMA_20261213T042703Z_04ze0xss_review.zip'
INV_SHA='95a68d5a663f46ccc6e951c8b85f9ab63859fc6e77bd1ea07748fd4fb44c350e'
PROJECTS=('PACA-AU','PACA-CA','OV-AU'); CLIN=('donor','specimen','sample'); EXPR=('exp_array','exp_seq')
KEYS=('icgc_sample_id','icgc_specimen_id','analysis_id','gene_model','platform','normalization_algorithm','assembly_version')
META=('raw_data_repository','raw_data_accession','experimental_protocol','alignment_algorithm','other_analysis_algorithm','sequencing_strategy','reference_sample_type')
PASS='PASS_SOURCE_EVIDENCE_HOLD_ENDPOINT_FEATURE_AND_INDEPENDENCE_LOCK'
MISSING={'','na','n/a','null','none','unknown','not available','not applicable','not reported','not provided','not specified','-','[not available]','[not applicable]','[not reported]'}
def sha(b): return hashlib.sha256(b).hexdigest()
def dump(p,x): p.write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8')
def rows(b): return list(csv.DictReader(io.StringIO(b.decode('utf-8')),delimiter='\t'))
def write_tsv(path, rr, fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fields,delimiter='\t',lineterminator='\n',extrasaction='ignore'); w.writeheader(); w.writerows(rr)
def number(x):
    try:
        n=float(x); return n if math.isfinite(n) else None
    except (ValueError,TypeError): return None
def timing(x):
    n=number(x)
    if str(x).strip().lower() in MISSING:return 'missing'
    return 'nonnumeric' if n is None else ('negative' if n<0 else 'positive' if n>0 else 'zero')
def endpoint(d):
    x=number(d['donor_survival_time']); y=number(d['donor_interval_of_last_followup']); s=d['donor_vital_status'].strip().lower()
    if s=='deceased':
        if timing(d['donor_survival_time'])!='positive':return 'death_time_'+timing(d['donor_survival_time'])
        return 'death_positive_followup_after_death' if y is not None and y>=0 and y>x else 'death_positive'
    if s=='alive':
        if timing(d['donor_interval_of_last_followup'])!='positive':return 'alive_followup_'+timing(d['donor_interval_of_last_followup'])
        return 'alive_positive_conflicting_times' if x is not None and x>=0 and x!=y else 'alive_positive'
    return 'unknown_vital_status'
def endpoint_time(d):
    s=d['donor_vital_status'].strip().lower(); return number(d['donor_survival_time'] if s=='deceased' else d['donor_interval_of_last_followup']) if s in ('alive','deceased') else None

def load_inputs(inv,r02):
    for p,h in [(inv,INV_SHA),(r02,R02_SHA)]:
        if sha(p.read_bytes())!=h:raise ValueError('exact parent archive SHA mismatch: '+str(p))
    with zipfile.ZipFile(inv) as a,zipfile.ZipFile(r02) as z:
        if a.testzip() or z.testzip():raise ValueError('CRC failure')
        s=json.loads(z.read('SUMMARY.json')); c=json.loads(z.read('CONFIG.json'))
        if s['status']!='PASS_FULL_EXPRESSION_AUDIT_HOLD_ENDPOINT_FEATURE_MAPPING' or s['errors'] or s['verified_objects']!=6322 or s['inventory_sha256']!=INV_SHA or sha(z.read('SCRIPT.py'))!=c['script_sha256']:raise ValueError('R02 status/provenance mismatch')
        m={r['key']:r for r in rows(gzip.decompress(a.read('OBJECT_MANIFEST.tsv.gz')))}; rr=rows(z.read('FILE_CHECKS.tsv')); lookup={r['key']:r for r in rr}
        expected={k for k,r in m.items() if r['type'] in CLIN or (r['project'] in PROJECTS and r['type'] in EXPR)}
        if len(rr)!=6322 or len(lookup)!=6322 or set(lookup)!=expected:raise ValueError('object inventory mismatch')
        for k,r in lookup.items():
            if r['status']!='PASS' or not re.fullmatch('[0-9a-f]{64}',r['sha256']) or any(r[x]!=m[k][x].strip('"') for x in ('project','donor','type','size','etag')):raise ValueError('object mismatch '+k)
        hdr={t:gzip.decompress(a.read('raw_headers/release_28/headers/'+t+'.tsv.gz')).decode().rstrip('\r\n').split('\t') for t in CLIN+EXPR}
        strata=json.loads(z.read('FEATURE_STRATA.json')); cat=rows(gzip.decompress(z.read('FEATURE_CATALOG.tsv.gz'))); cohort=json.loads(z.read('COHORT_AUDIT.json')); pairs=json.loads(z.read('PAIRED_AUDIT.json'))
    return lookup,hdr,strata,cat,cohort,pairs

def feature_audit(strata,cat):
    by={x['stratum_id']:x for x in strata}; lit=C.defaultdict(set); good=C.defaultdict(set); invalid=C.defaultdict(set); seen=set()
    for r in cat:
        s=r['stratum_id']; g=r['literal_feature_id']; k=(s,g); x=by[s]; total=int(r['groups_total']); n=int(r['groups_present']); v=int(r['groups_unique_valid_normalized'])
        if k in seen or total!=x['groups'] or r['subset']!=x['subset'] or not 0<=v<=n<=total:raise ValueError('catalog inconsistent')
        seen.add(k)
        if n==total:lit[s].add(g)
        if v==total:good[s].add(g)
        if v<total:invalid[s].add(g)
    for s,x in by.items():
        if len(lit[s])!=x['literal_intersection'] or len(good[s])!=x['unique_valid_normalized_intersection']:raise ValueError('catalog counts differ '+s)
    allrna=[s for s,x in by.items() if x['subset']=='all' and x['type']=='exp_seq']; common=set.intersection(*(good[s] for s in allrna)); probes=lit['S003']
    if len(common)!=47358 or len(probes)!=47265:raise ValueError('frozen catalog expected counts mismatch')
    bad_by_stratum={tuple(x[k] for k in ('project','type','platform','gene_model','normalization','assembly')):invalid[s] for s,x in by.items() if x['subset']=='all'}
    return {'catalog_rows':len(seen),'strict_all_rna_literal_ids':len(common),'array_probe_ids':len(probes),'strata':[{'stratum_id':s,'literal_intersection':len(lit[s]),'valid_intersection':len(good[s]),'nonuniversal_valid_ids':len(invalid[s])} for s in sorted(by)],'warning':'literal identity only; no mapping or duplicate collapse'},bad_by_stratum,common,probes

def read_checked(r,caches):
    k=r['key']; hits=[p/k for p in caches if (p/k).is_file()]
    if not hits:raise FileNotFoundError('missing cache: '+k)
    b=hits[0].read_bytes()
    if len(b)!=int(r['size']) or sha(b)!=r['sha256'] or hashlib.md5(b).hexdigest()!=r['etag']:raise ValueError('cache hash mismatch '+k)
    return b

def clinical(lookup,hdr,caches):
    idx={t:{} for t in CLIN}; keys={'donor':'icgc_donor_id','sample':'icgc_sample_id','specimen':'icgc_specimen_id'}
    for k,r in lookup.items():
        t=r['type']
        if t not in CLIN:continue
        rr=gzip.decompress(read_checked(r,caches)).decode().splitlines()
        if len(rr)!=int(r['rows']):raise ValueError('clinical rows mismatch '+k)
        for line in rr:
            vals=line.split('\t')
            if len(vals)!=len(hdr[t]):raise ValueError('clinical width '+k)
            d=dict(zip(hdr[t],vals)); id=(d['project_code'],d[keys[t]])
            if d['project_code']!=r['project'] or d['icgc_donor_id']!=r['donor'] or id in idx[t]:raise ValueError('clinical identity '+k)
            idx[t][id]=d
    if {t:len(x) for t,x in idx.items()}!={'donor':1695,'sample':19878,'specimen':4289}:raise ValueError('clinical row totals')
    for (p,s),r in idx['sample'].items():
        d=idx['donor'][p,r['icgc_donor_id']]; sp=idx['specimen'][p,r['icgc_specimen_id']]
        if sp['icgc_donor_id']!=d['icgc_donor_id'] or r['submitted_donor_id']!=d['submitted_donor_id'] or sp['submitted_donor_id']!=d['submitted_donor_id'] or r['submitted_specimen_id']!=sp['submitted_specimen_id']:raise ValueError('clinical chain mismatch')
    return idx

def scan_object(b,r,header,groups,invalid):
    # Exact parent group keys, all original rows; no expression values are written.
    pos={k:i for i,k in enumerate(header)}; keypos=[pos.get(k) for k in KEYS]; metapos=[pos.get(k) for k in META]; count=0
    expectp=r['project'].encode(); expectd=r['donor'].encode(); lastkey=None; lastgroup=None; lastbad=None
    with gzip.GzipFile(fileobj=io.BytesIO(b)) as f:
        for line in f:
            v=line.rstrip(b'\r\n').split(b'\t'); count+=1
            if len(v)!=len(header) or v[pos['project_code']]!=expectp or v[pos['icgc_donor_id']]!=expectd:raise ValueError('expression width/identity '+r['key'])
            q=tuple(v[i] if i is not None else b'' for i in keypos)
            if q!=lastkey:
                qstr=tuple(x.decode() for x in q); key=(r['project'],r['type'],r['donor'])+qstr
                if key not in groups:groups[key]={'rows':0,'meta':{k:set() for k in META},'submitted':set(),'suspect':{}}
                lastkey=q; lastgroup=groups[key]; lastbad=invalid[(r['project'],r['type'],qstr[4],qstr[3],qstr[5],qstr[6])]
            g=lastgroup; g['rows']+=1
            for k,i in zip(META,metapos):
                if i is not None:g['meta'][k].add(v[i])
            g['submitted'].add(v[pos['submitted_sample_id']]); gene=v[pos['gene_id']]
            if lastbad and gene in lastbad:
                # All columns compared for known non-universally valid IDs. Retain first row only, no values exported.
                a=g['suspect'].get(gene)
                if a is None:g['suspect'][gene]=[v,1,set()]
                else:
                    a[1]+=1;a[2].update(i for i,(x,y) in enumerate(zip(a[0],v)) if x!=y)
    if count!=int(r['rows']):raise ValueError('expression row count mismatch '+r['key'])
    return count

def profile_record(key,g,idx):
    p,t,d,s,sp,a,gm,plat,norm,assembly=key; dr=idx['donor'][p,d]; sr=idx['sample'][p,s]; pr=idx['specimen'][p,sp]
    if sr['icgc_donor_id']!=d or pr['icgc_donor_id']!=d or sr['icgc_specimen_id']!=sp or g['submitted']!={sr['submitted_sample_id'].encode()}:raise ValueError('expression clinical crosswalk')
    st=pr['specimen_type']; hist=pr['tumour_histological_type']; si=pr['specimen_interval']; ai=sr['analyzed_sample_interval']; ep=endpoint(dr); time=endpoint_time(dr)
    # No inference that specimen_interval is measured from diagnosis; comparison is hypothetical only.
    h=number(si); hypothetical='not_comparable' if h is None or time is None or time<=0 else ('after_or_at_endpoint_if_diagnosis_origin' if h>=time else 'before_endpoint_if_diagnosis_origin')
    return {'project':p,'type':t,'donor':d,'sample':s,'specimen':sp,'analysis':a,'platform':plat,'normalization':norm,'assembly':assembly,'gene_model':gm,'rows':g['rows'],'specimen_type':st,'primary_label':st in ('Primary tumour - solid tissue','Primary tumour - other'),'specimen_type_other':pr['specimen_type_other'],'histology':hist,'diagnosis':dr['donor_diagnosis_icd10'],'tumour_confirmed':pr['tumour_confirmed'],'treatment':pr['specimen_donor_treatment_type'],'specimen_interval':si,'specimen_interval_kind':timing(si),'analyzed_sample_interval':ai,'hypothetical_timing':hypothetical,'endpoint_flag':ep,'survival_raw':dr['donor_survival_time'],'followup_raw':dr['donor_interval_of_last_followup'],'vital_status':dr['donor_vital_status'],'age_raw':dr['donor_age_at_diagnosis'],'stage_raw':dr['donor_tumour_stage_at_diagnosis'],'submitted_donor':dr['submitted_donor_id'],'submitted_sample':sr['submitted_sample_id'],'metadata':{k:sorted(x.decode() for x in vv) for k,vv in g['meta'].items()},'duplicate_suspect_ids':sum(v[1]>1 for v in g['suspect'].values())}

def aggregate(rr):
    by={r['donor']:r['endpoint_flag'] for r in rr}; return {'groups':len(rr),'donors':len(by),'endpoint_flags':dict(C.Counter(by.values())),'timing_groups':dict(C.Counter(r['specimen_interval_kind'] for r in rr)),'hypothetical_timing_groups':dict(C.Counter(r['hypothetical_timing'] for r in rr))}
def subgroup_audit(rr):
    out=[]
    for p in PROJECTS:
        for t in ('either_expression',)+EXPR:
            subset=[r for r in rr if r['project']==p and (t=='either_expression' or r['type']==t)]
            for name,v in [('all',subset),('primary_label',[r for r in subset if r['primary_label']]),('primary_solid',[r for r in subset if r['specimen_type']=='Primary tumour - solid tissue']),('primary_other',[r for r in subset if r['specimen_type']=='Primary tumour - other'])]:
                out.append(dict(project=p,type=t,subset=name,**aggregate(v)))
            # Exact histology and source label, not a final pathological classification.
            for st,hist in sorted({(r['specimen_type'],r['histology']) for r in subset}):
                out.append(dict(project=p,type=t,subset='literal_histology',specimen_type=st,histology=hist,**aggregate([r for r in subset if (r['specimen_type'],r['histology'])==(st,hist)])))
    return out

def pair_records(rr):
    by=C.defaultdict(lambda:C.defaultdict(list))
    for r in rr:
        if r['project']=='PACA-AU':by[r['donor']][r['type']].append(r)
    paired=[]
    for donor,mods in by.items():
        if not all(mods[t] for t in EXPR):continue
        shared={(a['sample'],a['specimen']) for a in mods['exp_array'] for b in mods['exp_seq'] if a['primary_label'] and b['primary_label'] and (a['sample'],a['specimen'])==(b['sample'],b['specimen'])}
        recs=[r for r in mods['exp_array'] if (r['sample'],r['specimen']) in shared]
        paired.append({'donor':donor,'shared_primary_samples':len(shared),'histology':sorted({r['histology'] for r in recs}),'endpoint_flag':mods['exp_array'][0]['endpoint_flag'],'timing':sorted({r['specimen_interval_kind'] for r in recs})})
    return paired

def locate(name,root):
    home=P.Path.home(); opts=[home/'Downloads'/name]+sorted((home/root).glob('*/'+name)); found=[p for p in opts if p.is_file()]; return found[0] if found else opts[0]

def execute(a):
    a.output.mkdir(parents=True,exist_ok=True); run=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output)); print('RUN_DIR:',run,flush=True)
    summary={'status':'HOLD_INCOMPLETE','parent_r02_sha256':R02_SHA,'parent_inventory_sha256':INV_SHA,'no_modeling':True,'endpoint_lock':'HOLD','feature_mapping_lock':'HOLD','independence_lock':'HOLD','no_network':True}; errors=[]; allowed=['SUMMARY.json','ERRORS.json','FEATURE_EVIDENCE.json','SUBGROUP_EVIDENCE.json','PAIR_EVIDENCE.json','DUPLICATE_EVIDENCE.json','SOURCE_EVIDENCE.json','TIMING_EVIDENCE.json','SCRIPT.py']
    (run/'SCRIPT.py').write_bytes(P.Path(__file__).read_bytes())
    try:
        lookup,hdr,strata,cat,cohort,pairs=load_inputs(a.inventory,a.r02); fa,bad,common,probes=feature_audit(strata,cat); dump(run/'FEATURE_EVIDENCE.json',fa); del cat
        (run/'LOCAL_STRICT_RNA_LITERAL_IDS.txt').write_text('\n'.join(sorted(common))+'\n'); (run/'LOCAL_ARRAY_PROBE_IDS.txt').write_text('\n'.join(sorted(probes))+'\n')
        idx=clinical(lookup,hdr,a.cache); print('CLINICAL CACHE PASS',flush=True); bad={k:{x.encode() for x in vv} for k,vv in bad.items()}; groups={}; recs=[]; dup=C.defaultdict(lambda:{'groups_with_duplicates':0,'duplicate_ids':0,'different_columns':C.Counter()}); expr=[r for r in lookup.values() if r['type'] in EXPR]; bundles=C.defaultdict(list)
        for r in expr:bundles[r['project'],r['type'],r['donor']].append(r)
        seen_files=0; scanned_rows=0
        for j,(k,parts) in enumerate(sorted(bundles.items()),1):
            groups={}
            for r in sorted(parts,key=lambda x:x['key']):
                scanned_rows+=scan_object(read_checked(r,a.cache),r,hdr[r['type']],groups,bad); seen_files+=1
            for gk,g in groups.items():
                rec=profile_record(gk,g,idx); recs.append(rec); x=dup[(rec['project'],rec['type'],rec['platform'],rec['normalization'])]; suspects=[v for v in g['suspect'].values() if v[1]>1]; x['groups_with_duplicates']+=bool(suspects); x['duplicate_ids']+=len(suspects)
                for v in suspects:x['different_columns'].update(hdr[rec['type']][i] for i in v[2])
            if j%50==0 or j==len(bundles): print('SCAN',j,'/',len(bundles),'objects',seen_files,flush=True)
        if seen_files!=1237 or len(recs)!=736 or len({(r['project'],r['donor']) for r in recs})!=610:raise ValueError('expression totals differ')
        if scanned_rows!=sum(int(r['rows']) for r in expr):raise ValueError('expression row totals differ')
        for p in PROJECTS:
            for t in ('either_expression',)+EXPR:
                sub=[r for r in recs if r['project']==p and (t=='either_expression' or r['type']==t)]; x=cohort[p][t]; ag=aggregate(sub); pr=aggregate([r for r in sub if r['primary_label']]);
                if ag['groups']!=x['groups'] or ag['donors']!=x['donors'] or (sub and (ag['endpoint_flags']!=x['endpoint_flag_by_donor'] or pr['donors']!=x['primary_label']['donors'] or pr['endpoint_flags']!=x['primary_label']['endpoint_flag_by_donor'])):raise ValueError('R02 aggregate replay mismatch')
        expected_strata={tuple(x[k] for k in ('project','type','platform','gene_model','normalization','assembly')):x['groups'] for x in strata if x['subset']=='all'}
        observed_strata=dict(C.Counter(tuple(r[k] for k in ('project','type','platform','gene_model','normalization','assembly')) for r in recs))
        if observed_strata!=expected_strata:raise ValueError('R02 stratum replay mismatch')
        pp=pair_records(recs); shared=[x for x in pp if x['shared_primary_samples']>0];
        if len(pp)!=77 or len(shared)!=71 or dict(C.Counter(x['endpoint_flag'] for x in shared))!=pairs['shared_primary_endpoint_flags']:raise ValueError('R02 pair replay mismatch')
        dump(run/'LOCAL_PROFILE_EVIDENCE.json',recs); dump(run/'LOCAL_PAIR_EVIDENCE.json',pp)
        dump(run/'PAIR_EVIDENCE.json',{'donors_both':len(pp),'shared_primary':len(shared),'histology_combinations':dict(C.Counter(' | '.join(x['histology']) for x in shared)),'endpoint_flags':dict(C.Counter(x['endpoint_flag'] for x in shared)),'timing_combinations':dict(C.Counter(' | '.join(x['timing']) for x in shared))})
        dump(run/'SUBGROUP_EVIDENCE.json',subgroup_audit(recs)); da=[{'project':k[0],'type':k[1],'platform':k[2],'normalization':k[3],**v} for k,v in sorted(dup.items())];
        if sum(x['groups_with_duplicates'] for x in da if x['project']=='PACA-CA')!=264:raise ValueError('PACA-CA duplicate count mismatch')
        dump(run/'DUPLICATE_EVIDENCE.json',{'strata':da,'note':'differences are literal string comparisons within catalog-flagged IDs; no inference about biological meaning, no collapse'})
        src=[]; times=[]
        for p in PROJECTS:
            for t in EXPR:
                ss=[r for r in recs if r['project']==p and r['type']==t];
                if not ss:continue
                acc={x for r in ss for x in r['metadata']['raw_data_accession'] if x.strip()}; public_series=sorted(x for x in acc if re.fullmatch(r'(?:GSE|GPL)\d+',x));
                src.append({'project':p,'type':t,'profiles':len(ss),'accession_nonempty_distinct':len(acc),'accession_blank_profiles':sum(not any(x.strip() for x in r['metadata']['raw_data_accession']) for r in ss),'repository_combinations':dict(C.Counter(' | '.join(r['metadata']['raw_data_repository']) for r in ss)),'public_series_or_platform_accessions':public_series,'accession_prefixes':dict(C.Counter(re.match(r'[A-Za-z]+',x).group(0) if re.match(r'[A-Za-z]+',x) else 'other' for x in acc)),'distinct_protocol_combinations':len({tuple(r['metadata']['experimental_protocol']) for r in ss}),'distinct_alignment_combinations':len({tuple(r['metadata']['alignment_algorithm']) for r in ss})})
                pr=[r for r in ss if r['primary_label']]; times.append({'project':p,'type':t,'primary':aggregate(pr),'analyzed_sample_interval_kind':dict(C.Counter(timing(r['analyzed_sample_interval']) for r in pr)),'warning':'legacy specimen_interval origin not established; analyzed_sample_interval is not assumed to be patient entry time'})
        dump(run/'SOURCE_EVIDENCE.json',src);dump(run/'TIMING_EVIDENCE.json',times)
        summary.update(status=PASS,clinical_objects=5085,expression_objects=seen_files,expression_rows=scanned_rows,profiles=len(recs),donors=610,paired_primary=len(shared),strict_rna_literal_ids=len(common),script_sha256=sha((run/'SCRIPT.py').read_bytes()))
    except Exception as e:errors.append(repr(e)); print('HOLD:',repr(e),flush=True)
    summary['errors']=len(errors);dump(run/'SUMMARY.json',summary);dump(run/'ERRORS.json',errors)
    path=run/(run.name+'_review.zip')
    with zipfile.ZipFile(path,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n in allowed:
            if (run/n).is_file():z.write(run/n,n)
    print('REVIEW_ZIP:',path,flush=True); print('STATUS:',summary['status'],flush=True);return 0 if summary['status']==PASS else 2

class Tests(unittest.TestCase):
    def test_endpoint(self):
        d={'donor_survival_time':'10','donor_interval_of_last_followup':'11','donor_vital_status':'deceased'};self.assertEqual(endpoint(d),'death_positive_followup_after_death');d['donor_vital_status']='alive';self.assertEqual(endpoint(d),'alive_positive_conflicting_times');d['donor_survival_time']='';self.assertEqual(endpoint(d),'alive_positive')
    def test_timing(self):self.assertEqual([timing(x) for x in ['','NA','0','-2','5','bad']],['missing','missing','zero','negative','positive','nonnumeric'])
    def test_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p=P.Path(d);b=b'abc';(p/'x').write_bytes(b);r={'key':'x','size':'3','sha256':sha(b),'etag':hashlib.md5(b).hexdigest()};self.assertEqual(read_checked(r,[p]),b);r['sha256']='wrong';self.assertRaises(ValueError,read_checked,r,[p])
    def test_scan(self):
        h=['project_code','icgc_donor_id','submitted_sample_id','gene_id','normalized_read_count']+list(KEYS)+list(META); r={'project':'PACA-CA','donor':'D','type':'exp_seq','key':'x','rows':'2'}; base=['PACA-CA','D','SUB','G','1','S','SP','A','Ensembl','P','N','GRCh37']+['']*len(META); q=base.copy();q[4]='2'; b=gzip.compress(('\t'.join(base)+'\n'+'\t'.join(q)+'\n').encode()); groups={};bad={('PACA-CA','exp_seq','P','Ensembl','N','GRCh37'):{b'G'}}; self.assertEqual(scan_object(b,r,h,groups,bad),2);g=next(iter(groups.values()));self.assertEqual(g['suspect'][b'G'][1:], [2,{4}]);r['rows']='3';self.assertRaises(ValueError,scan_object,b,r,h,{},bad)
    def test_pair(self):
        a={'project':'PACA-AU','donor':'D','sample':'S','specimen':'SP','primary_label':True,'histology':'H','endpoint_flag':'alive_positive','specimen_interval_kind':'missing','type':'exp_array'}; b=dict(a,type='exp_seq');self.assertEqual(pair_records([a,b])[0]['shared_primary_samples'],1);b['sample']='T';self.assertEqual(pair_records([a,b])[0]['shared_primary_samples'],0)

def main():
    home=P.Path.home();ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--inventory',type=P.Path,default=locate(INV,'P6_ICGC_R28_FULL_INVENTORY_RUNS'));ap.add_argument('--r02',type=P.Path,default=locate(R02,'P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS'));ap.add_argument('--cache',type=P.Path,action='append');ap.add_argument('--output',type=P.Path,default=home/'P6_ICGC_R28_ENDPOINT_PROVENANCE_RUNS');ap.add_argument('--self-test',action='store_true');a=ap.parse_args();a.cache=a.cache or [home/'P6_ICGC_R28_CLINICAL_CROSSWALK_RUNS'/('CACHE_'+INV_SHA[:16]),home/'P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS'/('CACHE_'+INV_SHA[:16])]
    if a.self_test:
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));
        if not result.wasSuccessful():return 2
        if a.inventory.is_file() and a.r02.is_file():
            lookup,hdr,strata,cat,cohort,pairs=load_inputs(a.inventory,a.r02);print('PARENT_AND_CATALOG_PASS',feature_audit(strata,cat)[0]['strict_all_rna_literal_ids'])
        else:print('PARENT CHECK NOT RUN: supply --inventory and --r02 or place exact archives in default paths')
        return 0
    return execute(a)
if __name__=='__main__':sys.exit(main())
