#!/usr/bin/env python3
"""Collect original public clinical/sample evidence; no R, no packages, no fits.
Not a MetaGx export. No final eligibility, no inferred OS or patient identity.
Use only on a trusted device/runtime; never override system security.
"""
import argparse, collections, csv, datetime as dt, gzip, hashlib, io, json, os, re, tempfile, unittest, urllib.parse, urllib.request, zipfile
from pathlib import Path

PREFIX = 'P6_06B_CLIN_V073_PUBLIC_SOURCE_METADATA'
GEO = {'GSE71729':'UNC','GSE26712':'GSE26712','GSE32062':'GSE32062','GSE9891':'GSE9891','GSE13876':'GSE13876_DSS_EVIDENCE_ONLY'}
REG_SHA = 'f07aa8cdd701ad6b8f42ef6dbbe4b91181a6b94e4933fba81f64c84d350ab267'
HOSTS = {'www.ncbi.nlm.nih.gov','ncbi.nlm.nih.gov','ftp.ncbi.nlm.nih.gov','www.ebi.ac.uk','ftp.ebi.ac.uk'}
CAP = 24*1024*1024


def require(ok, code):
    if not ok: raise ValueError(code)

def sha(b): return hashlib.sha256(b).hexdigest()

def dump(p,x): p.write_text(json.dumps(x,indent=2,sort_keys=True,ensure_ascii=False)+'\n',encoding='utf-8')

def tsv(p,rows,fields):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fields,delimiter='\t'); w.writeheader(); w.writerows(rows)

def geo_url(acc,targ):
    return 'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?'+urllib.parse.urlencode({'acc':acc,'targ':targ,'view':'brief','form':'text'})

def allowed(url):
    p=urllib.parse.urlsplit(url)
    return p.scheme=='https' and p.hostname in HOSTS and not p.username and not p.password and p.port in (None,443)

class RestrictedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        require(allowed(newurl),'UNEXPECTED_REDIRECT')
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def fetch(url,cap=CAP):
    require(allowed(url),'UNEXPECTED_SOURCE_URL')
    op=urllib.request.build_opener(RestrictedRedirect())
    with op.open(urllib.request.Request(url,headers={'User-Agent':'Paper6-public-metadata/1.0','Accept':'*/*'}),timeout=90) as f:
        require(allowed(f.geturl()),'UNEXPECTED_FINAL_URL')
        b=f.read(cap+1)
        require(0<len(b)<=cap,'RESPONSE_SIZE_LIMIT')
        return b,{'url':url,'final_url':f.geturl(),'bytes':len(b),'sha256':sha(b),'content_type':f.headers.get('Content-Type',''),'retrieved_utc':dt.datetime.now(dt.timezone.utc).isoformat()}

def soft(b):
    text=b.decode('utf-8-sig')
    records=[]; cur=None
    for line in text.splitlines():
        line=line.strip()
        if line.startswith('^'):
            m=re.fullmatch(r'\^([A-Za-z]+)\s*=\s*(.+)',line)
            require(m is not None,'BAD_SOFT_ENTITY')
            cur={'kind':m[1].upper(),'id':m[2].strip(),'attributes':collections.defaultdict(list)};records.append(cur)
        elif line.startswith('!') and cur is not None:
            require('_table_begin' not in line.lower(),'UNEXPECTED_EXPRESSION_TABLE')
            m=re.match(r'!([^=]+?)\s*=\s*(.*)$',line)
            if m: cur['attributes'][m[1].strip()].append(m[2].strip())
    require(records,'NOT_SOFT_RESPONSE')
    return records

def series_roster(b,acc):
    q=[r for r in soft(b) if r['kind']=='SERIES' and r['id']==acc]
    require(len(q)==1,'SERIES_NOT_UNIQUE')
    ids=q[0]['attributes'].get('Series_sample_id',[])
    require(ids and len(set(ids))==len(ids) and all(re.fullmatch(r'GSM\d+',i) for i in ids),'SERIES_SAMPLE_IDS_INVALID')
    return set(ids)

def samples(b,expected):
    rows=[r for r in soft(b) if r['kind']=='SAMPLE']
    ids=[r['id'] for r in rows]
    require(ids and len(set(ids))==len(ids),'DUPLICATE_OR_EMPTY_GSM')
    require(all(re.fullmatch(r'GSM\d+',x) for x in ids),'BAD_GSM')
    require(set(ids)==expected,'SERIES_SAMPLE_ROSTER_MISMATCH')
    out=[]
    for r in rows:
        a=r['attributes']; p=a.get('Sample_platform_id',[])
        require(len(p)==1 and re.fullmatch(r'GPL\d+',p[0]),'MISSING_OR_AMBIGUOUS_PLATFORM')
        out.append({'gsm':r['id'],'platform':p[0],'title':' | '.join(a.get('Sample_title',[])),'source_name':' | '.join(v for k,vs in a.items() if k.startswith('Sample_source_name_ch') for v in vs),'attributes':a})
    return out

# Literal field names only; do not reinterpret times, disease labels, or missing values.
CATEGORY = re.compile(r'^(?:histolog(?:y|ic type|ical type)|histology type|tumou?r type|tissue(?: type| site)?|sample(?: type| site)?|site(?: of (?:tumou?r|sample|origin))?|primary site|stage|figo stage|grade|tumou?r grade|disease stage|vital status|survival status|event death|death event|os status|os event|treatment status|pretreatment)$',re.I)

def evidence(rows):
    fields=collections.Counter(); categories=collections.defaultdict(collections.Counter); attributes=collections.Counter()
    for r in rows:
        per=collections.defaultdict(set)
        for k,vs in r['attributes'].items():
            attributes[k]+=1
            if k.startswith('Sample_characteristics_ch'):
                for v in vs:
                    if ':' in v:
                        key,val=v.split(':',1); key=key.strip().lower();val=val.strip();per[key].add(val)
                    else: per['[unkeyed characteristics]'].add(v)
        for k,vs in per.items():
            fields[k]+=1
            if CATEGORY.fullmatch(k) and len(vs)==1:
                categories[k][next(iter(vs))]+=1
    return {'public_assays':len(rows),'platform_counts':dict(collections.Counter(r['platform'] for r in rows)),
            'attribute_presence':dict(attributes),'characteristic_presence':dict(fields),
            'literal_categorical_counts':{k:dict(c) for k,c in categories.items() if len(c)<=20 and all(len(v)<=100 for v in c)},
            'interpretation':'Public assays, not unique eligible MetaGx patients. No endpoint recoding or inferred eligibility.'}

def save_rows(p,rows):
    tsv(p,[{'gsm':r['gsm'],'platform':r['platform'],'title':r['title'],'source_name':r['source_name'],'attributes_json':json.dumps(r['attributes'],ensure_ascii=False,sort_keys=True)} for r in rows],['gsm','platform','title','source_name','attributes_json'])

def registry_tokens(b):
    require(sha(b)==REG_SHA,'REGISTRY_SHA_MISMATCH')
    t=b.decode('utf-8');m=re.search(r'(?m)^duplicates\s*<-\s*c\((.*?)\)\s*$',t,re.S|re.M)
    require(m is not None,'REGISTRY_BLOCK_NOT_FOUND')
    all_ids=re.findall(r'"([^"\r\n]+)"',m[1]);require(len(all_ids)==292 and len(set(all_ids))==292,'REGISTRY_COUNT')
    ids=[x.split(':')[1] for x in all_ids if re.fullmatch(r'GSE32062\.GPL6480_eset:GSM\d+',x)]
    require(len(ids)==len(set(ids))==81,'GSE32062_REGISTRY_COUNT')
    return ids

def registry_join(ids,rows):
    ix={r['gsm']:r for r in rows}; out=[]
    for g in ids:
        p=ix[g]['platform'] if g in ix else ''
        s='PUBLIC_GPL6480_MATCH' if p=='GPL6480' else 'ABSENT_PUBLIC_SERIES' if not p else 'PUBLIC_OTHER_PLATFORM'
        out.append({'gsm':g,'platform':p,'source_status':s})
    return dict(collections.Counter(r['source_status'] for r in out)),out

def table_summary(b,require_sdrf=False):
    text=b.decode('utf-8-sig')
    require(not text.lstrip().startswith('<'),'NOT_TSV')
    records=list(csv.reader(io.StringIO(text,newline=''),delimiter='\t'))
    records=[r for r in records if any(v.strip() for v in r)]
    require(len(records)>=2 and len(records[0])>=2,'EMPTY_OR_INVALID_TSV')
    header=records[0];width=len(header)
    require(all(len(r)==width for r in records[1:]),'RAGGED_TSV')
    if require_sdrf: require('Source Name' in header and 'Array Design REF' in header,'SDRF_REQUIRED_COLUMNS_ABSENT')
    fields=[{'position':i+1,'name':k,'nonempty':sum(bool(r[i].strip()) for r in records[1:])} for i,k in enumerate(header)]
    out={'data_rows':len(records)-1,'column_inventory':fields}
    if require_sdrf:
        out['unique_source_names']=len({r[header.index('Source Name')] for r in records[1:] if r[header.index('Source Name')]})
        out['array_design_counts']=dict(collections.Counter(r[header.index('Array Design REF')] for r in records[1:]))
        out['literal_factor_counts']={}
        for i,k in enumerate(header):
            if re.fullmatch(r'Factor Value\[(DiseaseStage|EventDeath|EventProgression|OptimalDebulking)\]',k,re.I):
                c=collections.Counter(r[i] for r in records[1:]);
                if len(c)<=20: out['literal_factor_counts'][k]=dict(c)
    return out

def ebi_sdrf_url(info):
    # Official BioStudies /info returns FTP directory. Accept only its expected study directory.
    link=info.get('ftpLink','');p=urllib.parse.urlsplit(link)
    require(p.scheme in ('ftp','https') and p.hostname=='ftp.ebi.ac.uk' and not p.username and not p.password,'EBI_FTP_LINK_UNVERIFIED')
    require(re.fullmatch(r'/biostudies/(?:fire|nfs)/[A-Za-z0-9_./-]+/E-MTAB-386/?',p.path) and '..' not in p.path.split('/'),'EBI_STUDY_PATH_UNVERIFIED')
    return 'https://ftp.ebi.ac.uk'+p.path.rstrip('/')+'/Files/E-MTAB-386.sdrf.txt'

def run(a):
    os.umask(0o077); a.output.mkdir(parents=True,exist_ok=True)
    run=Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output)); local=run/'LOCAL_SOURCE';local.mkdir()
    report={'status':'HOLD','no_R_execution':True,'no_model_fitting':True,'no_eligibility_authorization':True,'sources':{},'studies':{},'errors':[]}
    def get(name,url,cap=CAP):
        b,rec=fetch(url,cap);(local/name).write_bytes(b);report['sources'][name]=rec;return b
    def step(name,fn):
        try: return fn()
        except Exception as e:
            msg=str(e); code=msg if re.fullmatch('[A-Z0-9_]+',msg) else 'SEE_LOCAL_ERROR'
            report['errors'].append({'step':name,'exception':type(e).__name__,'code':code})
            with (local/'ERRORS.txt').open('a',encoding='utf-8') as f: f.write(name+': '+repr(e)+'\n')
            print('HOLD:',name,code,flush=True)
    selected={}
    for acc,role in GEO.items():
        def collect(acc=acc,role=role):
            sb=get(acc+'_series.soft',geo_url(acc,'self')); ids=series_roster(sb,acc)
            mb=get(acc+'_samples.soft',geo_url(acc,'gsm'));rows=samples(mb,ids)
            save_rows(local/(acc+'_PUBLIC_SAMPLE_METADATA.tsv'),rows); selected[acc]=rows
            report['studies'][acc]={'role':role,'status':'PASS_PUBLIC_ROSTER_EVIDENCE',**evidence(rows)}
            print('PASS:',acc,len(rows),flush=True)
        step(acc,collect)
    def clinical():
        b=get('GSE32062_clinical_info.txt.gz','https://ftp.ncbi.nlm.nih.gov/geo/series/GSE32nnn/GSE32062/suppl/GSE32062_clinical_info.txt.gz',2*1024*1024)
        with gzip.GzipFile(fileobj=io.BytesIO(b)) as f: x=f.read(8*1024*1024+1)
        require(len(x)<=8*1024*1024,'CLINICAL_UNCOMPRESSED_LIMIT');(local/'GSE32062_clinical_info.txt').write_bytes(x)
        report['GSE32062_author_clinical_table']=table_summary(x)
    step('GSE32062_AUTHOR_CLINICAL_TABLE',clinical)
    def reg():
        require('GSE32062' in selected,'GSE32062_PUBLIC_ROSTER_UNAVAILABLE')
        opts=[a.registry] if a.registry else sorted((Path.home()/'P6_NEW_BENCHMARK_RUNS').glob('P6_06B_CLIN_V067*/patientselection.config.local'))
        p=next((p for p in opts if p.is_file() and sha(p.read_bytes())==REG_SHA),None);require(p is not None,'PINNED_REGISTRY_UNAVAILABLE')
        counts,rows=registry_join(registry_tokens(p.read_bytes()),selected['GSE32062']);tsv(local/'GSE32062_PUBLIC_REGISTRY_JOIN.tsv',rows,['gsm','platform','source_status'])
        report['GSE32062_registry']={'pinned_sha256':REG_SHA,'counts':counts,'status':'PUBLIC_SOURCE_MEMBERSHIP_ONLY_NOT_METAGX_JOIN'}
    step('GSE32062_REGISTRY',reg)
    def ebi():
        if a.sdrf:
            require(a.sdrf.is_file() and a.sdrf.stat().st_size<=CAP,'LOCAL_SDRF_MISSING_OR_TOO_LARGE');b=a.sdrf.read_bytes();(local/'E-MTAB-386.sdrf.txt').write_bytes(b);report['sources']['E-MTAB-386.sdrf.txt']={'origin':'USER_SUPPLIED_LOCAL_FILE_NOT_NETWORK_VERIFIED','bytes':len(b),'sha256':sha(b)}
        else:
            info=get('E-MTAB-386_info.json','https://www.ebi.ac.uk/biostudies/api/v1/studies/E-MTAB-386/info',1024*1024)
            b=get('E-MTAB-386.sdrf.txt',ebi_sdrf_url(json.loads(info)),4*1024*1024)
        report['studies']['E-MTAB-386']={'status':'PASS_SDRF_TABLE_EVIDENCE',**table_summary(b,True)}
    step('E-MTAB-386',ebi)
    report['status']='PASS_PUBLIC_SOURCE_EVIDENCE_HOLD_LOCAL_METAGX_ELIGIBILITY' if not report['errors'] else 'PARTIAL_PUBLIC_SOURCE_EVIDENCE_HOLD_LOCAL_METAGX_ELIGIBILITY'
    report['script_sha256']=sha(Path(__file__).read_bytes())
    dump(run/'SUMMARY.json',report)
    (run/'SCRIPT.py').write_bytes(Path(__file__).read_bytes())
    (run/'SHA256SUMS.txt').write_text(''.join(f'{sha((run/n).read_bytes())}  {n}\n' for n in ('SUMMARY.json','SCRIPT.py')),encoding='utf-8')
    z=run/(run.name+'_review.zip')
    with zipfile.ZipFile(z,'x',compression=zipfile.ZIP_DEFLATED) as f:
        for n in ('SUMMARY.json','SCRIPT.py','SHA256SUMS.txt'): f.write(run/n,n)
    print('STATUS:',report['status'],'\nREVIEW_ZIP:',z,flush=True)

class Tests(unittest.TestCase):
    def test_series(self): self.assertEqual(series_roster(b'^SERIES = GSE1\n!Series_sample_id = GSM1\n','GSE1'),{'GSM1'})
    def test_samples(self):
        q=b'^SAMPLE = GSM1\n!Sample_platform_id = GPL6480\n!Sample_characteristics_ch1 = stage: III\n!Sample_characteristics_ch1 = os: 1\n'
        r=samples(q,{'GSM1'});self.assertEqual(evidence(r)['literal_categorical_counts'],{'stage':{'III':1}})
    def test_bad_roster(self):
        with self.assertRaises(ValueError):samples(b'^SAMPLE = GSM1\n!Sample_platform_id = GPL1\n',{'GSM2'})
    def test_table_rejected(self):
        with self.assertRaises(ValueError):soft(b'^SAMPLE = GSM1\n!sample_table_begin\n')
    def test_registry_join(self): self.assertEqual(registry_join(['GSM1','GSM2','GSM3'],[{'gsm':'GSM1','platform':'GPL6480'},{'gsm':'GSM2','platform':'GPL570'}])[0],{'PUBLIC_GPL6480_MATCH':1,'PUBLIC_OTHER_PLATFORM':1,'ABSENT_PUBLIC_SERIES':1})
    def test_sdrf(self): self.assertEqual(table_summary(b'Source Name\tArray Design REF\tFactor Value[EventDeath]\nA\tA-MEXP-931\t0\nA\tA-MEXP-1811\t0\n',True)['unique_source_names'],1)
    def test_ebi(self):
        self.assertEqual(ebi_sdrf_url({'ftpLink':'ftp://ftp.ebi.ac.uk/biostudies/fire/E-MTAB/386/E-MTAB-386'}),'https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB/386/E-MTAB-386/Files/E-MTAB-386.sdrf.txt')
        with self.assertRaises(ValueError):ebi_sdrf_url({'ftpLink':'ftp://example.org/biostudies/fire/E-MTAB/386/E-MTAB-386'})
    def test_bad_html(self):
        with self.assertRaises(ValueError):soft(b'<html>Access denied</html>')
    def test_tsv(self):
        with self.assertRaises(ValueError):table_summary(b'a\tb\n1\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--output',type=Path,default=Path.home()/'P6_NEW_BENCHMARK_RUNS');p.add_argument('--registry',type=Path);p.add_argument('--sdrf',type=Path);a=p.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests));raise SystemExit(0 if r.wasSuccessful() else 1)
    run(a)
