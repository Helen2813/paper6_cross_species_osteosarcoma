#!/usr/bin/env python3
"""Read-only recovery of the documented Paper 6 02g_v3 orthology artifacts.
Search exact historical artifact names in project locations, ZIPs, and local Git.
No network, no checkout, no fitting, no survival/expression reads, no new orthology.
A unique 11964-pair candidate is NOT an authenticated historical freeze.
"""
import argparse, collections as C, csv, datetime as dt, hashlib, io, itertools, json, os, pathlib as P, re, shutil, subprocess, sys, tempfile, unittest, zipfile

PREFIX='P6_ICGC_R28_HISTORICAL_BRIDGE_RECOVERY'
PARENT='P6_ICGC_R28_PANEL_ORTHOLOGY_RECON_20261213T202912Z_ycgcherk_review.zip'
PARENT_SHA='4ce19f97c2b266faacc9d425088dbbc3d6a4d3f8f784a06aef667058cb6a99f1'
RAW_SHA='0f790c341ed62180408cd774e6e4b1ed36083fb051e6ec4002c053844d30e9ea'
OLD_RAW_SHA='c0e62e579b50164c21b0157c2621c4dad47f81ea6a21f5867ca6015cad01cb80'
SCRIPT_SHA='3c608f3b7d65f82d5b170720f7c695ddeb6421fe2ec02172dfd7c944d0accc27'
SCRIPT='02g_build_transcriptomewide_outcome_blind_ortholog_bridge_v3.py'
PRIMARY='primary_outcome_blind_ortholog_bridge.tsv'
RAW='ensembl_current_dog_human_biomart_raw.tsv'
CONTRACT='ortholog_bridge_contract.json'
META='ensembl_current_snapshot_metadata.json'
KNOWN={PRIMARY,RAW,CONTRACT,META,'transport_feature_sets.tsv','feature_set_summary.tsv','mapping_funnel.tsv','current_one2one_mapping_audit.tsv','dog2_feature_symbol_resolution.tsv','historical_biomart_mapping_sensitivity.tsv',SCRIPT}
ANCHORS={PRIMARY,RAW,CONTRACT,META}
SUPPLEMENTAL={'summary.json'}
EXPECTED=11964
PANELS={'A00_BASELINE_ALL':20157,'A01_BASELINE_CODING':18180,'A02_CODING_EXACT_UNIQUE':15302,'A03_CODING_STRICT_PROBE':15133,'A04_DUAL_CODING_STRICT_PROBE':15034,'H01_HISTORY_DUAL_CODING_STRICT_PROBE':249,'H02_EXPANDED_DUAL_CODING_STRICT_PROBE':15079,'R00_RNA_LITERAL_COMMON':47358,'R01_RNA_RECIPROCAL':31174,'R02_RNA_CODING':18501,'R03_RNA_DUAL_CODING':18232}
TRANSPORT={'primary_dog2_to_target_os':11815,'secondary_dog2_to_gse21257':8754,'stress_dog2_to_gse39055':10227,'common_dog2_target_gse21257':8743,'common_all_four':8652,'symbol-concordant primary sensitivity':11740}
HUMAN=re.compile(r'ENSG[0-9]{11}\Z'); DOG=re.compile(r'ENSCAFG[0-9]{11}\Z')
CAP=64*1024**2; MAX_ZIP_ENTRIES=250000; MAX_GIT_OUTPUT=128*1024**2
PRUNE={'.git','.venv','venv','.envs','__pycache__','node_modules','.Rproj.user','.cache','.mypy_cache','.pytest_cache','.tox'}

def need(ok,msg):
    if not ok: raise ValueError(msg)
def bh(b):return hashlib.sha256(b).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def jwrite(p,obj):
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def tsv(p,header,rows):
    with p.open('x',encoding='utf8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(header);w.writerows(rows)
def table(b):
    r=csv.reader(io.StringIO(b.decode('utf-8-sig'),newline=''),delimiter='\t');h=next(r,[])
    need(h and len(h)==len(set(h)),'BAD_HEADER')
    rows=[]
    for x in r:
        need(len(x)==len(h),'BAD_ROW_WIDTH');rows.append(x);need(len(rows)<=500000,'ROW_CAP')
    return h,rows

def pair_digest(s):return bh(''.join(f'{h}\t{d}\n' for h,d in sorted(s)).encode())
def pairsets(b,expected=EXPECTED):
    h,r=table(b);cols=[];sets={}
    if not r:return h,len(r),cols,sets
    hi=[i for i in range(len(h)) if HUMAN.fullmatch(r[0][i]) and all(HUMAN.fullmatch(x[i]) for x in r)]
    di=[i for i in range(len(h)) if DOG.fullmatch(r[0][i]) and all(DOG.fullmatch(x[i]) for x in r)]
    for i,j in itertools.product(hi,di):
        s={(x[i],x[j]) for x in r};nh=len({x for x,y in s});nd=len({y for x,y in s});key=pair_digest(s)
        ok=len(r)==len(s)==nh==nd==expected
        cols.append({'human_column':h[i],'dog_column':h[j],'unique_pairs':len(s),'unique_human':nh,'unique_dog':nd,'canonical_pair_sha256':key,'expected_bijection':ok})
        if ok:sets[key]=s
    return h,len(r),cols,sets

def load_panels(p):
    need(sha(p)==PARENT_SHA,'PANEL_PARENT_SHA_MISMATCH')
    with zipfile.ZipFile(p) as z:
        need(len(z.namelist())==len(set(z.namelist())) and z.testzip() is None,'PANEL_PARENT_ZIP_INVALID')
        j=json.loads(z.read('SUMMARY.json'));need(j['steps']['PUBLIC_PANEL_EVIDENCE']=='PASS','PANEL_EVIDENCE_NOT_PASS')
        for k,v in j['evidence_sha256'].items():need(bh(z.read(k))==v,'PARENT_EVIDENCE_HASH_MISMATCH:'+k)
        h,r=table(z.read('PUBLIC_PANEL_GENES.tsv'));need(h==['panel','human_ensembl_gene'],'BAD_PANEL_HEADER')
    d=C.defaultdict(set)
    for k,g in r:
        need(k in PANELS and HUMAN.fullmatch(g) and g not in d[k],'INVALID_PANEL_ROW');d[k].add(g)
    need({k:len(v) for k,v in d.items()}==PANELS,'PANEL_COUNTS_MISMATCH');return dict(d)

def default_panel():
    h=P.Path.home();base=h/'P6_ICGC_R28_PANEL_ORTHOLOGY_RECON_RUNS'
    paths=sorted(base.glob('*/'+PARENT))+[h/'Downloads'/PARENT]
    return next((p for p in paths if p.is_file()),paths[-1])

def allowed_name(n):return n in KNOWN or n in SUPPLEMENTAL

def bounded_read(f):
    b=f.read(CAP+1);need(len(b)<=CAP,'ARTIFACT_SIZE_CAP');return b

class Recovery:
    def __init__(self,dest,expected=EXPECTED):
        self.dest=dest;self.expected=expected;self.records=[];self.errors=[];self.blobs={};self.sets={};self.seen=set();self.stats=C.Counter();self.skipped_zips=[];self.roots=[]
    def error(self,source,e):self.errors.append({'source':str(source),'type':type(e).__name__,'message':str(e)[:300]})
    def add(self,name,source,group,b,origin):
        need(allowed_name(name),'OUT_OF_SCOPE_ARTIFACT');need(len(b)<=CAP,'ARTIFACT_SIZE_CAP')
        key=(name,source)
        if key in self.seen:return
        self.seen.add(key);dig=bh(b);r={'name':name,'source':source,'group':group,'origin':origin,'sha256':dig,'bytes':len(b),'status':'FOUND'}
        if name==RAW:
            r['matches_documented_raw_sha256']=dig==RAW_SHA
            r['matches_historical_sensitivity_sha256']=dig==OLD_RAW_SHA
        if name==SCRIPT:r['matches_previous_mac_script_sha256']=dig==SCRIPT_SHA
        if name=='feature_set_summary.tsv':
            try:
                h,rows=table(b);evidence=[]
                for x in rows:
                    for label,n in TRANSPORT.items():
                        if label not in x:continue
                        numeric={k:int(v.replace(',','')) for k,v in zip(h,x) if re.fullmatch(r'[0-9]+(?:,[0-9]{3})*',v)}
                        evidence.append({'label':label,'documented_count':n,'numeric_cells':numeric,'columns_matching_documented_count':[k for k,v in numeric.items() if v==n]})
                r['transport_summary_label_evidence']=evidence;r['header']=h
            except Exception as e:r['transport_summary_parse_hold']=str(e)[:200]
        if name==PRIMARY:
            try:
                h,n,cols,sets=pairsets(b,self.expected);r.update(header=h,rows=n,pair_columns=cols,status='CANDIDATE_EXPECTED_BIJECTION' if sets else 'HOLD_NO_EXPECTED_EXPLICIT_ID_BIJECTION')
                for k,v in sets.items():self.sets[k]=v
            except Exception as e:r.update(status='HOLD_PRIMARY_PARSE',error_type=type(e).__name__,error=str(e)[:200])
        # Keep known annotation artifacts only. Source script and secondary tables
        # are inventoried but not exported. Mismatched raw snapshots not exported.
        if name in {PRIMARY,CONTRACT,META,'summary.json','transport_feature_sets.tsv','feature_set_summary.tsv'} or (name==RAW and dig==RAW_SHA):
            if name.endswith('.json'):
                try:need(isinstance(json.loads(b),dict),'NOT_JSON_OBJECT')
                except Exception as e:r.update(status='HOLD_INVALID_METADATA_JSON',error=str(e)[:120]);self.records.append(r);return
            # Original bytes preserved under full digest; repeated sources deduped.
            out='RECOVERED/'+dig+'/'+name
            if (dig,name) not in self.blobs:
                p=self.dest/out;p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f:f.write(b)
                self.blobs[dig,name]=out
            r['review_member']=out
        self.records.append(r)
    def loose(self,p):
        try:
            if p.is_symlink() or not p.is_file():return
            name=p.name
            with p.open('rb') as f:b=bounded_read(f)
            self.add(name,str(p),str(p.parent),b,'FILE')
        except Exception as e:self.error(p,e)
    def archive(self,p):
        self.stats['zip_examined']+=1
        try:
            with zipfile.ZipFile(p) as z:
                a=z.infolist();need(len(a)<=MAX_ZIP_ENTRIES,'ZIP_ENTRY_CAP')
                # Windows-produced zips can contain backslash separators.
                def norm(s):return s.replace('\\','/')
                counts=C.Counter(norm(i.filename) for i in a if not i.is_dir());names={n for n in counts if n.rsplit('/',1)[-1] in ANCHORS}
                dirs={n.rpartition('/')[0] for n in names}
                for i in a:
                    if i.is_dir():continue
                    s=norm(i.filename);parent,_,name=s.rpartition('/')
                    if name not in KNOWN and not (name=='summary.json' and parent in dirs):continue
                    if counts[s]!=1:self.error(f'{p}!{s}',ValueError('DUPLICATE_MEMBER'));continue
                    try:
                        need(i.file_size<=CAP,'ARTIFACT_SIZE_CAP')
                        with z.open(i) as f:b=bounded_read(f)
                        need(len(b)==i.file_size,'ZIP_MEMBER_LENGTH_MISMATCH')
                        self.add(name,f'{p}!{s}',f'{p}!{parent}',b,'ZIP')
                    except Exception as e:self.error(f'{p}!{s}',e)
        except Exception as e:self.error(p,e)
    def scan(self,roots):
        seen_dirs=set();seen_files=set()
        for root in roots:
            root=P.Path(root).expanduser();self.roots.append({'path':str(root),'exists':root.exists()})
            if root.is_symlink():self.error(root,ValueError('SYMLINK_ROOT_SKIPPED'));continue
            if root.is_file():
                if root.suffix.lower()=='.zip':self.archive(root)
                elif root.name in KNOWN:self.loose(root)
                else:self.error(root,ValueError('UNSUPPORTED_ROOT_FILE'))
                continue
            if not root.is_dir():continue
            for base,dirs,files in os.walk(root,followlinks=False,onerror=lambda e:self.error(getattr(e,'filename',root),e)):
                p=P.Path(base);resolved=p.resolve()
                if resolved in seen_dirs:dirs[:]=[];continue
                seen_dirs.add(resolved)
                # Exclude output root, VCS storage and environment/cache trees.
                dirs[:]=[n for n in dirs if n not in PRUNE and not n.startswith('.venv') and not (p/n).is_symlink() and (p/n).resolve()!=self.dest.parent.resolve()]
                self.stats['directories_examined']+=1
                fset=set(files);has_anchor=bool(fset&ANCHORS)
                for name in files:
                    q=p/name
                    if q.is_symlink():continue
                    if name.startswith(PREFIX+'_') and q.suffix.lower()=='.zip':continue
                    if name not in KNOWN and not(name=='summary.json' and has_anchor) and q.suffix.lower()!='.zip':continue
                    r=q.resolve()
                    if r in seen_files:continue
                    seen_files.add(r)
                    if q.suffix.lower()=='.zip':self.archive(q)
                    else:self.loose(q)
    def git(self,repo):
        if not repo.is_dir():return {'status':'HOLD_REPO_MISSING'}
        env=dict(os.environ,GIT_OPTIONAL_LOCKS='0',GIT_NO_LAZY_FETCH='1',GIT_TERMINAL_PROMPT='0',GIT_NO_REPLACE_OBJECTS='1')
        def call(*args,timeout=90):
            r=subprocess.run(['git','-C',str(repo),*args],stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env,timeout=timeout)
            need(r.returncode==0,'GIT_'+args[0].upper()+'_FAILED:'+r.stderr.decode(errors='replace')[:150]);return r.stdout
        try:
            top=call('rev-parse','--show-toplevel').decode().strip();need(P.Path(top).resolve()==repo.resolve(),'REPO_ROOT_MISMATCH')
            head=call('rev-parse','HEAD').decode().strip();listing=call('rev-list','--objects','--all')
            need(len(listing)<=MAX_GIT_OUTPUT,'GIT_OBJECT_LIST_CAP')
            # Match exact known historical artifact names. A summary is eligible
            # only in a documented 02g_v3 path, not arbitrary Git summaries.
            matched=0
            for line in listing.decode('utf8',errors='replace').splitlines():
                oid,sep,path=line.partition(' ')
                if not sep or not re.fullmatch('[0-9a-f]{40,64}',oid):continue
                name=path.rsplit('/',1)[-1]
                if name not in KNOWN and not(name=='summary.json' and '/02g_v3/' in '/'+path):continue
                src=f'git:{oid}:{path}';matched+=1
                try:
                    if call('cat-file','-t',oid).strip()!=b'blob':continue
                    size=int(call('cat-file','-s',oid));need(size<=CAP,'ARTIFACT_SIZE_CAP')
                    b=call('cat-file','blob',oid);need(len(b)==size,'GIT_BLOB_SIZE_MISMATCH')
                    self.add(name,src,'git_path:'+path.rpartition('/')[0],b,'GIT_BLOB')
                except Exception as e:self.error(src,e)
            # These are local history commits mentioning the original exact path;
            # not proof that a particular blob belonged to one specific commit.
            log=call('log','--all','-n','30','--format=%H','--','results/ortholog_bridge/02g_v3/'+PRIMARY).decode().splitlines()
            return {'status':'PASS_LOCAL_REFS_SCAN','head':head,'matching_object_entries':matched,'commits_touching_expected_primary_path':log,'scope':'reachable local refs only; untracked files, reflogs, dangling objects, remotes not included'}
        except Exception as e:self.error('git:'+str(repo),e);return {'status':'HOLD_GIT_SCAN','type':type(e).__name__,'message':str(e)[:300]}
    def finish(self,panels):
        keys=sorted(self.sets)
        raw=[r for r in self.records if r.get('matches_documented_raw_sha256')]
        state='HOLD_NO_EXPECTED_PRIMARY_BIJECTION' if not keys else 'HOLD_MULTIPLE_DISTINCT_PRIMARY_BIJECTIONS' if len(keys)>1 else 'CANDIDATE_BIJECTION_FOUND_HOLD_ORIGINAL_PROVENANCE'
        if not any(r['name']==PRIMARY for r in self.records):state='HOLD_PRIMARY_ARTIFACT_NOT_FOUND'
        out={'status':state,'orthology_lock':'HOLD','primary_candidates':len(keys),'candidate_pair_sha256':keys,'documented_raw_sha_matches':len(raw),'raw_and_primary_same_source_group':any(r['group']==s['group'] and r['origin']!='GIT_BLOB' for r in raw for s in self.records if s['status']=='CANDIDATE_EXPECTED_BIJECTION'),'intersection_status':'NOT_RUN','documented_transport_counts':TRANSPORT,'transport_counts_reconciled':False,'transport_summary_sources_with_label_evidence':sum(bool(r.get('transport_summary_label_evidence')) for r in self.records),'scan_errors':len(self.errors),'scan_error_free':not self.errors,'panel_parent_verified':panels is not None}
        if len(keys)==1:
            s=self.sets[keys[0]];d=dict(s);need(len(d)==len(s)==len(set(d.values()))==self.expected,'CANDIDATE_BIJECTION_MISMATCH')
            tsv(self.dest/'PUBLIC_CANDIDATE_ORTHOLOG_PAIRS.tsv',['human_ensembl_gene','dog_ensembl_gene'],sorted(s))
            if panels is not None:
                hits={k:v&d.keys() for k,v in panels.items()}
                tsv(self.dest/'ORTHOLOG_INTERSECTION_COUNTS.tsv',['panel','human_panel_genes','candidate_pairs_in_panel','candidate_bridge_pairs'],((k,len(panels[k]),len(hits[k]),len(s)) for k in sorted(hits)))
                tsv(self.dest/'PUBLIC_CANDIDATE_ORTHOLOG_INTERSECTIONS.tsv',['panel','human_ensembl_gene','dog_ensembl_gene'],((k,g,d[g]) for k in sorted(hits) for g in sorted(hits[k])))
                out['candidate_intersections']={k:len(v) for k,v in sorted(hits.items())};out['intersection_status']='PASS_CANDIDATE_ONLY_HOLD_PROVENANCE'
        return out

def main(a):
    a.output.mkdir(parents=True,exist_ok=True);dest=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output));print('RUN_DIR:',dest,flush=True)
    rec=Recovery(dest);panels=None;panel_error=None
    if not a.discover_only:
        try:panels=load_panels(a.panel);print('PASS_PANEL_PARENT',flush=True)
        except Exception as e:panel_error={'type':type(e).__name__,'message':str(e)[:200]};print('HOLD_PANEL_PARENT; recovery continues',flush=True)
    home=P.Path.home();roots=a.root if a.root else [a.repo,home/'Downloads',home/'Desktop',home/'P6_NEW_BENCHMARK_RUNS',home/'Documents'/'paper6']
    rec.scan(roots);gitinfo=rec.git(a.repo) if not a.no_git else {'status':'NOT_REQUESTED'}
    summary=rec.finish(panels);summary.update(panel_parent_sha256=PARENT_SHA,panel_parent_error=panel_error,git=gitinfo,roots=rec.roots,scan_counts=dict(rec.stats),artifacts_found=len(rec.records),script_sha256=sha(P.Path(__file__)),no_network=True,no_repository_writes=True,no_modeling=True,scope='exact named artifacts in enumerated folders, ZIP member listings and reachable local git refs; not a full disk search; no nested archive or tar scan; original primary bridge hash not documented in old log')
    jwrite(dest/'ARTIFACT_INVENTORY.json',rec.records);jwrite(dest/'SCAN_ERRORS.json',rec.errors)
    shutil.copyfile(P.Path(__file__),dest/'SCRIPT.py');summary['evidence_sha256']={p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob('*')) if p.is_file()};jwrite(dest/'SUMMARY.json',summary)
    zp=dest/(dest.name+'_review.zip')
    with zipfile.ZipFile(zp,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.rglob('*')):
            if p.is_file() and p!=zp:z.write(p,p.relative_to(dest).as_posix())
    print('STATUS:',summary['status']);print('ARTIFACTS_FOUND:',len(rec.records));print('REVIEW_ZIP:',zp,flush=True)
    return 0 if summary['primary_candidates']==1 and not rec.errors and not panel_error else 2

class Tests(unittest.TestCase):
    def test_pair_bijection(self):
        b=b'dog\thuman\nENSCAFG00000000001\tENSG00000000001\nENSCAFG00000000002\tENSG00000000002\n';h,n,c,s=pairsets(b,2);self.assertEqual(n,2);self.assertEqual(len(s),1);self.assertTrue(c[0]['expected_bijection'])
    def test_duplicate_and_versioned(self):
        for rows in ['ENSG00000000001\tENSCAFG00000000001\n'*2,'ENSG00000000001.1\tENSCAFG00000000001\nENSG00000000002.1\tENSCAFG00000000002\n']:
            self.assertFalse(pairsets(('h\td\n'+rows).encode(),2)[3])
    def test_ambiguity(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Recovery(P.Path(tmp),1)
            for i in (1,2):r.add(PRIMARY,str(i),'g',f'h\td\nENSG00000000001\tENSCAFG{i:011d}\n'.encode(),'FILE')
            self.assertEqual(r.finish({'X':{'ENSG00000000001'}})['status'],'HOLD_MULTIPLE_DISTINCT_PRIMARY_BIJECTIONS');self.assertFalse((P.Path(tmp)/'PUBLIC_CANDIDATE_ORTHOLOG_PAIRS.tsv').exists())
    def test_zip_and_summary_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=P.Path(tmp);o=p/'out';o.mkdir();q=p/'test.zip'
            with zipfile.ZipFile(q,'w') as z:
                z.writestr('a\\'+PRIMARY,'h\td\nENSG00000000001\tENSCAFG00000000001\n');z.writestr('a/summary.json','{}');z.writestr('other/summary.json','{}');z.writestr('a/clinical.tsv','DO001')
            r=Recovery(o,1);r.archive(q);self.assertEqual({x['name'] for x in r.records},{PRIMARY,'summary.json'});self.assertEqual(r.finish({'X':{'ENSG00000000001'}})['candidate_intersections'],{'X':1});self.assertEqual(len(list(o.glob('RECOVERED/*/*'))),2)
    def test_same_set_multiple_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=P.Path(tmp);r=Recovery(p,1);b=b'h\td\nENSG00000000001\tENSCAFG00000000001\n';r.add(PRIMARY,'a','g1',b,'FILE');r.add(PRIMARY,'b','g2',b,'FILE');self.assertEqual(len(r.blobs),1);s=r.finish(None);self.assertEqual(s['primary_candidates'],1);self.assertEqual(s['orthology_lock'],'HOLD')
    def test_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=P.Path(tmp);r=Recovery(p);r.scan([p/'missing']);s=r.finish(None);self.assertEqual(s['status'],'HOLD_PRIMARY_ARTIFACT_NOT_FOUND');self.assertFalse(r.roots[0]['exists'])
    def test_wrong_raw_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=P.Path(tmp);r=Recovery(p);r.add(RAW,'a','a',b'unrelated','FILE');self.assertFalse(r.records[0]['matches_documented_raw_sha256']);self.assertFalse(r.blobs)
    def test_loose_and_excluded_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=P.Path(tmp);root=p/'root';root.mkdir();o=p/'out'/'run';o.mkdir(parents=True);(root/PRIMARY).write_text('h\td\nENSG00000000001\tENSCAFG00000000001\n');(root/'summary.json').write_text('{}');(root/'clinical.tsv').write_text('DO001');(root/'.git').mkdir();(root/'.git'/PRIMARY).write_text('should not be read');r=Recovery(o,1);r.scan([root,root]);self.assertEqual(len(r.records),2);self.assertFalse(r.errors)
    def test_transport_evidence_not_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=P.Path(tmp);r=Recovery(p);r.add('feature_set_summary.tsv','a','g',b'feature_set\tn_genes\nprimary_dog2_to_target_os\t11815\n','FILE');e=r.records[0]['transport_summary_label_evidence'][0];self.assertEqual(e['columns_matching_documented_count'],['n_genes']);self.assertFalse(r.finish(None)['transport_counts_reconciled'])
    @unittest.skipUnless(shutil.which('git'),'Git unavailable')
    def test_deleted_git_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=P.Path(tmp);repo=p/'repo';repo.mkdir();o=p/'out';o.mkdir()
            def g(*a):subprocess.run(['git','-C',str(repo),*a],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
            g('init');g('config','user.name','Test');g('config','user.email','test@example.invalid');rel='results/ortholog_bridge/02g_v3/'+PRIMARY;x=repo/rel;x.parent.mkdir(parents=True);x.write_text('h\td\nENSG00000000001\tENSCAFG00000000001\n');g('add','.');g('commit','-m','fixture');g('rm',rel);g('commit','-m','remove');before=subprocess.check_output(['git','-C',str(repo),'status','--porcelain']);r=Recovery(o,1);info=r.git(repo);self.assertEqual(info['status'],'PASS_LOCAL_REFS_SCAN');self.assertEqual(len(r.sets),1);self.assertFalse(x.exists());self.assertEqual(before,subprocess.check_output(['git','-C',str(repo),'status','--porcelain']))

def cli():
    home=P.Path.home();repo=home/'Documents'/'paper6_cross_species_osteosarcoma'
    if not repo.is_dir() and (home/'Desktop'/'paper6_cross_species_osteosarcoma').is_dir():repo=home/'Desktop'/'paper6_cross_species_osteosarcoma'
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=P.Path,default=repo);p.add_argument('--root',action='append',type=P.Path,help='Search only these roots instead of defaults; repeat as needed. A root can be a ZIP.');p.add_argument('--panel',type=P.Path,default=default_panel());p.add_argument('--output',type=P.Path,default=home/'P6_ICGC_R28_HISTORICAL_BRIDGE_RECOVERY_RUNS');p.add_argument('--discover-only',action='store_true',help='Recover artifacts without requiring the panel ZIP (e.g. on the old Windows machine).');p.add_argument('--no-git',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful() else 1
    return main(a)
if __name__=='__main__':sys.exit(cli())
