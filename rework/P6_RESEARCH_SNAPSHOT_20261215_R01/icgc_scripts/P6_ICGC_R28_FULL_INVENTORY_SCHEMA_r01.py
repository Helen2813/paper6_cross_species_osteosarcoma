#!/usr/bin/env python3
"""Paper 6: ICGC Release 28 full inventory and bounded schema pilot.
No expression matrices, endpoints, predictions or metrics are built.
Python standard library + curl (macOS). Every invocation creates a new run.
"""
import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile

BASE = 'https://object.genomeinformatics.org/icgc25k-open'
BUCKET = 'icgc25k-open'
NS = '{http://s3.amazonaws.com/doc/2006-03-01/}'
PROJECTS = ('PACA-AU','PACA-CA','PACA-CN','OV-AU','OV-CN','PAAD-US','OV-US')
CLIN = ('donor','sample','specimen')
EXPR = ('exp_array','exp_seq')
SOURCE_ZIP_SHA256 = 'ec1b64902b35154d66702682e5472b8e9e64a5b50433d14879be67c834a76ec6'
EXPECTED = {'OV-AU': {'n': 1000,
           'sha256': '418bb19f07a61a8c1d9423c0262bdc3ef7ef71af320b69e943edacdd7c7bf147',
           'truncated': True},
 'OV-CN': {'n': 151,
           'sha256': '318f8706c2f3233f24c645b474e61d74f6ba395414fa0605aee0241ed0694d97',
           'truncated': False},
 'OV-US': {'n': 1000,
           'sha256': '4c85b1a7c594de76a4673f0f229682369b050a34e439c5437a159b8984d69894',
           'truncated': True},
 'PAAD-US': {'n': 1000,
             'sha256': '29e7a44cdb0a7d3c35e14ec911d82d5d6c98a1d731cd5e3754b03888f13f477f',
             'truncated': True},
 'PACA-AU': {'n': 1000,
             'sha256': '6e0af8e7d427e8f68e7e0b2f53dd69a7bc25a9bfa905c8335c87fac737097e21',
             'truncated': True},
 'PACA-CA': {'n': 994,
             'sha256': '14bc2c07dd9bc33d59d0df745cae706821e09801f944c4cbbf997250f52acd8b',
             'truncated': True},
 'PACA-CN': {'n': 16,
             'sha256': '51f71f3a82a725314395cdba0b6f12dd800a16b32986bc7e552aeb5fbffdaaf3',
             'truncated': False}}
CAP = 2 * 1024 * 1024
HEADER_CAP = 128 * 1024
HEADER_TOTAL_CAP = 2 * 1024 * 1024
RAW_CAP = 64 * 1024 * 1024


def sha(b): return hashlib.sha256(b).hexdigest()

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False)+'\n', encoding='utf-8')

def request(url, max_bytes=None):
    cmd = ['curl','-fsSL','--retry','3','--retry-delay','2','--connect-timeout','15','--max-time','120']
    if max_bytes is not None:
        cmd += ['--max-filesize',str(max_bytes)]
    p = subprocess.run(cmd+[url], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if p.returncode:
        raise RuntimeError('curl exit %s: %s: %s' % (p.returncode,url,p.stderr.decode(errors='replace').strip()))
    if max_bytes is not None and len(p.stdout)>max_bytes:
        raise ValueError('response larger than cap: '+url)
    return p.stdout


def safe_key(key):
    p = pathlib.PurePosixPath(key)
    if not key or p.is_absolute() or '..' in p.parts or '\\' in key or str(p)!=key:
        raise ValueError('unsafe key: '+repr(key))
    return key


def parse_page(raw, prefix):
    root = ET.fromstring(raw)
    if root.tag != NS+'ListBucketResult':
        raise ValueError('not S3 ListBucketResult')
    def get(k): return root.findtext(NS+k)
    if get('Name') != BUCKET or get('Prefix') != prefix:
        raise ValueError('bucket/prefix mismatch')
    if root.findall(NS+'CommonPrefixes'):
        raise ValueError('unexpected grouped listing')
    rows = []
    for node in root.findall(NS+'Contents'):
        k = node.findtext(NS+'Key')
        if not k or not k.startswith(prefix): raise ValueError('out-of-prefix key')
        # S3 can contain directory markers; keep them in the manifest.
        safe_key(k.rstrip('/'))
        size = int(node.findtext(NS+'Size'))
        etag = node.findtext(NS+'ETag')
        modified = node.findtext(NS+'LastModified')
        if size < 0 or not etag or not modified: raise ValueError('invalid object metadata')
        rows.append({'key':k,'size':size,'etag':etag,'last_modified':modified})
    if int(get('KeyCount')) != len(rows): raise ValueError('KeyCount mismatch')
    tr = get('IsTruncated')
    if tr not in ('true','false'): raise ValueError('invalid IsTruncated')
    tok = get('NextContinuationToken')
    if tr=='true' and not tok: raise ValueError('truncated page without continuation token')
    return rows, tr=='true', tok


def fingerprint(rows):
    triples = [(r['key'],r['size'],r['etag']) for r in rows]
    return sha(json.dumps(triples,ensure_ascii=False,separators=(',',':')).encode())


def list_prefix(prefix, name, run, fetch=request, expected=None):
    seen, tokens, objects, pages = set(), set(), [], []
    token = None
    folder = run/'raw_pages'/name
    folder.mkdir(parents=True,exist_ok=False)
    while True:
        if len(pages)>=10000: raise ValueError('page cap reached, incomplete inventory')
        params = {'list-type':'2','prefix':prefix}
        if token is not None: params['continuation-token']=token
        url = BASE+'?'+urllib.parse.urlencode(params)
        raw = fetch(url)
        file = folder/('page_%05d.xml' % (len(pages)+1))
        file.write_bytes(raw)
        rows, truncated, nxt = parse_page(raw,prefix)
        if not pages and expected is not None:
            actual={'n':len(rows),'sha256':fingerprint(rows),'truncated':truncated}
            dump(folder/'FIRST_PAGE_COMPARISON.json',{'expected':expected,'observed':actual,'match':actual==expected})
            if actual!=expected: raise ValueError('first page differs from provided source audit; inspect before proceeding: '+name)
        for r in rows:
            if r['key'] in seen: raise ValueError('duplicate object across pages: '+r['key'])
            seen.add(r['key']); objects.append(r)
        pages.append({'page':len(pages)+1,'request_url':url,'xml_sha256':sha(raw),'count':len(rows),'truncated':truncated,'next_token':nxt})
        if not truncated: break
        if not rows or nxt in tokens: raise ValueError('empty or repeating continuation page')
        tokens.add(nxt); token=nxt
    dump(folder/'PAGES.json',pages)
    print('[LIST]',name,'pages',len(pages),'objects',len(objects),flush=True)
    return objects, len(pages)


def classify(row, project):
    parts=row['key'].split('/')
    if len(parts)==6 and parts[:3]==['release_28','data',project] and re.fullmatch(r'DO\d+',parts[3]) and re.fullmatch(r'part-\d+\.gz',parts[5]):
        return parts[3],parts[4]
    return '', '(other)'


def write_tsv(path, rows, cols, compressed=False):
    opener = gzip.open if compressed else open
    with opener(path,'wt',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,delimiter='\t',extrasaction='ignore',lineterminator='\n'); w.writeheader(); w.writerows(rows)


def download(row, run, cap=CAP, directory='payload', fetch=request):
    key=safe_key(row['key'])
    if row['size']>cap: raise ValueError('object exceeds pilot cap: '+key)
    url=BASE+'/'+urllib.parse.quote(key,safe='/')
    raw=fetch(url, max_bytes=cap)
    if len(raw)!=row['size']: raise ValueError('object size mismatch: '+key)
    etag=row['etag'].strip('"')
    md5_match = (hashlib.md5(raw).hexdigest()==etag.lower()) if re.fullmatch(r'[a-fA-F0-9]{32}',etag) else None
    if md5_match is False: raise ValueError('object ETag differs from MD5; inspect: '+key)
    path=run/directory/key
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(raw)
    return path, {'key':key,'url':url,'size':len(raw),'sha256':sha(raw),'etag':row['etag'],'etag_md5_match':md5_match}


def gzip_profile(path):
    widths=collections.Counter(); total=0; n=0; nonempty=0
    with gzip.open(path,'rb') as f:
        while True:
            line=f.readline(RAW_CAP+1)
            if not line: break
            total+=len(line)
            if total>RAW_CAP: raise ValueError('uncompressed pilot exceeds cap')
            n+=1
            row=line.rstrip(b'\r\n')
            if row:
                nonempty+=1
                widths[row.count(b'\t')+1]+=1
    if nonempty==0: raise ValueError('empty gzip payload')
    return {'gzip_crc_read_to_eof':True,'lines':n,'nonempty_lines':nonempty,'uncompressed_bytes':total,'tab_field_count_histogram':dict(sorted(widths.items()))}


def pilot_plan(project, rows):
    by=collections.defaultdict(lambda:collections.defaultdict(list))
    for row in rows:
        donor,typ=classify(row,project)
        if donor and row['size']>0: by[donor][typ].append(row)
    eligible=sorted(d for d,ts in by.items() if all(ts.get(t) and all(x['size']<=CAP for x in ts[t]) for t in CLIN))
    if not eligible: return [],[{'project':project,'reason':'NO_COMPLETE_CLINICAL_PILOT_DONOR'}]
    chosen=set(); plan={}; holds=[]
    for typ in EXPR:
        if not any(ts.get(typ) for ts in by.values()): continue
        candidates=[d for d in eligible if any(r['size']<=CAP for r in by[d].get(typ,[]))]
        if not candidates:
            holds.append({'project':project,'type':typ,'reason':'NO_BOUNDED_EXPRESSION_PILOT_WITH_CLINICAL_FILES'}); continue
        d=candidates[0]; chosen.add(d)
        row=min((x for x in by[d][typ] if x['size']<=CAP),key=lambda r:r['key'])
        plan[row['key']] = (d,typ,row)
    if not chosen: chosen.add(eligible[0])
    for d in sorted(chosen):
        for typ in CLIN:
            for r in by[d][typ]: plan[r['key']] = (d,typ,r)
    return [plan[k] for k in sorted(plan)],holds


def review(run, status):
    # Exclude the pilot biological payload. Include raw listing, schemas and audit results.
    out=run/(run.name+'_review.zip')
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(run.rglob('*')):
            if not f.is_file() or f==out or 'payload' in f.relative_to(run).parts: continue
            z.write(f,f.relative_to(run))
    with zipfile.ZipFile(out) as z:
        if z.testzip() is not None: raise ValueError('review ZIP CRC failure')
    print('STATUS:',status,flush=True); print('RUN_DIR:',run,flush=True); print('REVIEW_ZIP:',out,flush=True)


def execute(run):
    status='HOLD_INVENTORY_INCOMPLETE'; errors=[]
    summary={'input_review_zip_sha256':SOURCE_ZIP_SHA256,'source':BASE,'release':'release_28','projects':list(PROJECTS),'mode':'METADATA_AND_BOUNDED_SCHEMA_PILOT_ONLY','no_modeling':True,'list_complete':False}
    dump(run/'CONFIG.json',{'base':BASE,'project_order':PROJECTS,'pilot_cap_bytes':CAP,'header_cap_bytes':HEADER_CAP,'header_total_cap_bytes':HEADER_TOTAL_CAP,'uncompressed_pilot_cap':RAW_CAP,'expected_first_pages':EXPECTED,'selection':'lexicographically first donor with all three metadata types and bounded expression object for each present modality; first key; no outcome selection'})
    (run/'SCRIPT.py').write_bytes(pathlib.Path(__file__).read_bytes())
    try:
        catalog={}; extra={}; pages={}
        for project in PROJECTS:
            catalog[project],pages[project]=list_prefix('release_28/data/'+project+'/',project,run,expected=EXPECTED[project])
        for name in ('headers','summary_files','projects_files'):
            extra[name],pages[name]=list_prefix('release_28/'+name+'/',name,run)
        manifest=[]; counts=[]; cohort=[]; donors_all={}
        for project,rows in catalog.items():
            groups=collections.defaultdict(list); donors=collections.defaultdict(set)
            for r in rows:
                d,t=classify(r,project); groups[t].append(r)
                if d: donors[t].add(d)
                manifest.append(dict(r,project=project,donor=d,type=t))
            for t,g in sorted(groups.items()): counts.append({'project':project,'type':t,'objects':len(g),'distinct_donors':len(donors[t]),'compressed_bytes':sum(x['size'] for x in g)})
            common=set.intersection(*(donors[t] for t in CLIN)); donors_all[project]=set().union(*donors.values())
            cohort.append({'project':project,'pages':pages[project],'objects':len(rows),'any_donor':len(donors_all[project]),'donor_metadata':len(donors['donor']),'sample_metadata':len(donors['sample']),'specimen_metadata':len(donors['specimen']),'all_three_metadata_types':len(common),'exp_array':len(donors['exp_array']),'exp_seq':len(donors['exp_seq']),'exp_array_plus_metadata':len(common&donors['exp_array']),'exp_seq_plus_metadata':len(common&donors['exp_seq']),'expression_either_plus_metadata':len(common&(donors['exp_array']|donors['exp_seq']))})
        write_tsv(run/'OBJECT_MANIFEST.tsv.gz',manifest,['project','donor','type','key','size','etag','last_modified'],True)
        write_tsv(run/'TYPE_COUNTS.tsv',counts,['project','type','objects','distinct_donors','compressed_bytes'])
        write_tsv(run/'COHORT_COUNTS.tsv',cohort,list(cohort[0]))
        overlap=[]
        for i,a in enumerate(PROJECTS):
            for b in PROJECTS[i+1:]: overlap.append({'project_a':a,'project_b':b,'exact_icgc_donor_id_overlap':len(donors_all[a]&donors_all[b])})
        write_tsv(run/'EXACT_ICGC_ID_OVERLAP.tsv',overlap,list(overlap[0]))
        extra_rows=[dict(r,section=section) for section,rows in extra.items() for r in rows]
        write_tsv(run/'EXTRA_OBJECT_MANIFEST.tsv',extra_rows,['section','key','size','etag','last_modified'])
        summary.update({'list_complete':True,'pages':pages,'cohort_counts':cohort,'exact_icgc_id_overlap_is_not_proof_of_independence':True})
        status='HOLD_SCHEMA_PILOT_INCOMPLETE'
        header_checks=[]; header_bytes=0; skipped=[]
        for row in sorted(extra['headers'],key=lambda r:r['key']):
            if not row['size'] or row['key'].endswith('/'): continue
            if row['size']>HEADER_CAP or header_bytes+row['size']>HEADER_TOTAL_CAP:
                skipped.append({'key':row['key'],'size':row['size'],'reason':'header_cap'}); continue
            try:
                _,check=download(row,run,cap=HEADER_CAP,directory='raw_headers'); header_checks.append(check); header_bytes+=row['size']
            except Exception as e: errors.append({'stage':'header','key':row['key'],'error':str(e)})
        dump(run/'HEADER_CAPTURE.json',{'downloaded':header_checks,'skipped':skipped})
        if not header_checks: errors.append({'stage':'header','error':'No nonempty bounded header objects captured'})
        if skipped: errors.append({'stage':'header','error':'One or more nonempty header objects skipped by cap; manual schema review required'})
        checks=[]
        for project,rows in catalog.items():
            plan,holds=pilot_plan(project,rows); errors.extend(holds)
            for donor,typ,row in plan:
                try:
                    path,check=download(row,run); check.update(gzip_profile(path)); check.update({'project':project,'donor':donor,'type':typ}); checks.append(check)
                except Exception as e: errors.append({'stage':'pilot','key':row['key'],'error':str(e)})
            print('[PILOT]',project,'planned',len(plan),'verified',sum(x['project']==project for x in checks),flush=True)
        dump(run/'PILOT_FILE_CHECKS.json',checks)
        summary.update({'header_objects_verified':len(header_checks),'pilot_objects_verified':len(checks),'pilot_payload_excluded_from_review':True})
        if not errors: status='PASS_FULL_INVENTORY_SCHEMA_PILOT_HOLD_ENDPOINT_MAPPING'
    except Exception as e:
        errors.append({'stage':'run','error':repr(e)})
        print('[HOLD]',repr(e),file=sys.stderr,flush=True)
    summary.update({'status':status,'errors_or_holds':errors})
    dump(run/'SUMMARY.json',summary)
    review(run,status)
    return 0 if status.startswith('PASS_') else 2


def self_test():
    def page(prefix,keys,truncated=False,token=None):
        r=ET.Element(NS+'ListBucketResult')
        for k,v in [('Name',BUCKET),('Prefix',prefix),('KeyCount',str(len(keys))),('IsTruncated',str(truncated).lower())]: ET.SubElement(r,NS+k).text=v
        if token is not None: ET.SubElement(r,NS+'NextContinuationToken').text=token
        for key in keys:
            n=ET.SubElement(r,NS+'Contents')
            for k,v in [('Key',key),('Size','5'),('ETag','"abc"'),('LastModified','2024-07-18T00:00:00Z')]: ET.SubElement(n,NS+k).text=v
        return ET.tostring(r)
    pre='release_28/data/PACA-AU/'; k1=pre+'DO1/donor/part-00000.gz'; k2=pre+'DO1/sample/part-00000.gz'
    def check(name,fn): fn(); print('[TEST PASS]',name)
    def reject(fn):
        try: fn()
        except (ValueError,ET.ParseError): return
        raise AssertionError('expected rejection')
    with tempfile.TemporaryDirectory() as t:
        d=pathlib.Path(t)
        def positive():
            replies=iter([page(pre,[k1],True,'a+/='),page(pre,[k2])]); urls=[]
            def fake(url): urls.append(url); return next(replies)
            rows,n=list_prefix(pre,'ok',d,fetch=fake)
            assert n==2 and [r['key'] for r in rows]==[k1,k2]
            assert urllib.parse.parse_qs(urllib.parse.urlsplit(urls[1]).query)['continuation-token']==['a+/=']
        check('pagination and URL-encoded opaque continuation token',positive)
        def dup():
            replies=iter([page(pre,[k1],True,'a'),page(pre,[k1])]); reject(lambda:list_prefix(pre,'dup',d,fetch=lambda u:next(replies)))
        check('duplicate keys rejected',dup)
        def repeat():
            replies=iter([page(pre,[k1],True,'a'),page(pre,[k2],True,'a')]); reject(lambda:list_prefix(pre,'repeat',d,fetch=lambda u:next(replies)))
        check('repeated continuation token rejected',repeat)
        check('truncation without token rejected',lambda:reject(lambda:parse_page(page(pre,[k1],True),pre)))
        check('wrong prefix rejected',lambda:reject(lambda:parse_page(page(pre,[k1]),pre+'other/')))
        def badcount():
            root=ET.fromstring(page(pre,[k1])); root.find(NS+'KeyCount').text='2'; reject(lambda:parse_page(ET.tostring(root),pre))
        check('wrong KeyCount rejected',badcount)
        def mismatch(): reject(lambda:list_prefix(pre,'mismatch',d,fetch=lambda u:page(pre,[k1]),expected={'n':0}))
        check('source first-page mismatch rejected',mismatch)
        def prof():
            p=d/'sample.gz'; p.write_bytes(gzip.compress(b'a\tb\n1\t2\n')); x=gzip_profile(p); assert x['lines']==2 and x['tab_field_count_histogram']=={2:2}
        check('gzip CRC/row width profiling',prof)
        def down():
            b=gzip.compress(b'a\tb\n'); row={'key':k1,'size':len(b),'etag':'"'+hashlib.md5(b).hexdigest()+'"'}; p,c=download(row,d,fetch=lambda u,max_bytes:b); assert p.read_bytes()==b and c['etag_md5_match'] is True
            reject(lambda:download(dict(row,size=len(b)+1),d,fetch=lambda u,max_bytes:b))
            reject(lambda:download(dict(row,etag='"'+'0'*32+'"'),d,fetch=lambda u,max_bytes:b))
        check('download size and MD5 checks',down)
        def plan_test():
            rs=[]
            for donor,types in [('DO1',CLIN),('DO2',CLIN+EXPR)]:
                for typ in types: rs.append({'key':pre+donor+'/'+typ+'/part-00000.gz','size':1})
            plan,holds=pilot_plan('PACA-AU',rs); assert len(plan)==5 and not holds and all(d=='DO2' for d,_,_ in plan)
        check('deterministic outcome-blind pilot selection',plan_test)
    print('SELF_TEST PASS 10/10')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true'); p.add_argument('--output-dir',type=pathlib.Path,default=pathlib.Path.home()/'P6_ICGC_R28_FULL_INVENTORY_RUNS'); args=p.parse_args()
    if args.self_test: self_test(); return 0
    args.output_dir.mkdir(parents=True,exist_ok=True)
    stamp=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run=pathlib.Path(tempfile.mkdtemp(prefix='P6_ICGC_R28_FULL_INVENTORY_SCHEMA_'+stamp+'_',dir=args.output_dir))
    return execute(run)

if __name__=='__main__': sys.exit(main())
