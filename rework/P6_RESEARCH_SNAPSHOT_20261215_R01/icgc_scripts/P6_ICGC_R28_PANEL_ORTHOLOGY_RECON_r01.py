#!/usr/bin/env python3
"""Outcome-blind feature panel construction and READ-ONLY historical bridge intake.
No survival labels, expressions, model fitting, network, or repository writes.
The new panels are evidence candidates, not a scientific freeze. An identified
historical bridge with the expected number of pairs still requires provenance
adjudication; file name/count alone cannot certify the original freeze.
"""
import argparse, collections as C, csv, datetime as dt, gzip, hashlib, io, itertools, json, pathlib as P, re, shutil, sys, tempfile, unittest, zipfile

PREFIX='P6_ICGC_R28_PANEL_ORTHOLOGY_RECON'
HIST=('P6_ICGC_R28_HISTORICAL_PROBE_SPECIFICITY_20261213T200148Z_3u7y56va_review.zip','22173511cfa89869ea596a91f5b40167efc60ed72c4590f671e74d555ba89e2b','P6_ICGC_R28_HISTORICAL_PROBE_SPECIFICITY_RUNS')
R03=('P6_ICGC_R28_GENE_BRIDGE_R03_TAXON_REPAIR_20261213T195012Z_udfrdz96_review.zip','e511622e762837a3bb05ccde07cfc5ab4864f582cd0a29a87ddf459af37e674b','P6_ICGC_R28_IDENTITY_ENDPOINT_GENE_BRIDGE_RUNS')
REPO=P.Path.home()/'Documents/paper6_cross_species_osteosarcoma'
BRIDGE_DIR='results/ortholog_bridge/02g_v3'
BRIDGE_SCRIPT='scripts/02g_build_transcriptomewide_outcome_blind_ortholog_bridge_v3.py'
EXPECTED_PAIRS=11964
RAW_SHA='0f790c341ed62180408cd774e6e4b1ed36083fb051e6ec4002c053844d30e9ea'
OLD_RAW_SHA='c0e62e579b50164c21b0157c2621c4dad47f81ea6a21f5867ca6015cad01cb80'
HUMAN=re.compile(r'ENSG[0-9]{11}\Z'); DOG=re.compile(r'ENSCAFG[0-9]{11}\Z')
MAX_TABLE=100*1024**2
STRICT='INTENDED_EXACT_NO_OTHER_WITHIN_ONE'
BASE='candidate_reciprocal_xref_in_strict_rna'
HIST_OK='CANDIDATE_RECIPROCAL_IN_COMMON_RNA'


def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def bh(b):return hashlib.sha256(b).hexdigest()
def write_json(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def tsv(p,header,rows):
    with p.open('x',encoding='utf8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(header);w.writerows(rows)
def zrows(z,n):
    with io.TextIOWrapper(z.open(n),encoding='utf8',newline='') as f:
        r=csv.DictReader(f,delimiter='\t');need(r.fieldnames and len(set(r.fieldnames))==len(r.fieldnames),'BAD_HEADER:'+n)
        a=list(r);need(all(None not in x and None not in x.values() for x in a),'BAD_ROW:'+n);return a
def keyed(rows,k):
    m={r[k]:r for r in rows};need(len(m)==len(rows) and all(m),'DUPLICATE_OR_EMPTY:'+k);return m
def split(s):return set(filter(None,s.split('|')))
def locate(spec):
    h=P.Path.home(); n,_,root=spec
    a=sorted((h/root).glob('*/'+n))+[h/'Downloads'/n]
    return next((p for p in a if p.is_file()),a[-1])
def open_bound(p,spec):
    need(sha(p)==spec[1],'INPUT_SHA_MISMATCH:'+spec[0]);z=zipfile.ZipFile(p)
    need(len(z.namelist())==len(set(z.namelist())) and z.testzip() is None,'INPUT_ZIP_INVALID:'+spec[0]);return z

def classify(g,exact,near):
    if not g:return 'NO_ANNOTATED_CANDIDATE'
    if g not in exact:return 'INTENDED_NEAR_ONLY' if g in near else 'INTENDED_NOT_HIT'
    if exact-{g}:return 'EXACT_OTHER_GENE_HIT'
    if near-{g}:return 'ONE_SUBSTITUTION_OTHER_GENE_HIT'
    return STRICT

# Intentionally no use of expression values or outcomes.
def panels_from_tables(pb,rb,history,arch,sp):
    need(set(pb)==set(sp),'PROBE_UNIVERSE_MISMATCH')
    panels=C.defaultdict(set);mappings=C.defaultdict(set);counts=C.Counter()
    def add(name,g,p=None):
        panels[name].add(g)
        if p:mappings[name].add((g,p))
    for g,r in rb.items():
        need(HUMAN.fullmatch(g),'BAD_RNA_ID')
        add('R00_RNA_LITERAL_COMMON',g)
        if r['status']=='reciprocal_unique':
            add('R01_RNA_RECIPROCAL',g)
            if r['gene_type']=='protein-coding':
                add('R02_RNA_CODING',g)
                if arch.get(g)=='protein_coding':add('R03_RNA_DUAL_CODING',g)
    for pid,x in sp.items():
        p=pb[pid];h=history.get(p['historical_entrez'],{})
        e=p['ensembl_candidate'] if p['status']==BASE else ''
        recovered=h.get('ensembl_candidate','') if p['status']=='not_in_current_human_gene_info' and h.get('mapping_status')==HIST_OK else ''
        need(not(e and recovered) and x['r03_candidate']==e and x['history_candidate']==recovered,'MAPPING_EVIDENCE_MISMATCH:'+pid)
        group='R03_BASELINE' if e else 'HISTORY_CANDIDATE' if recovered else 'OTHER'
        need(x['evidence_group']==group,'GROUP_MISMATCH:'+pid)
        exact=split(x['exact_gene_hits']);near=split(x['one_substitution_only_gene_hits'])
        need(not exact&near and len(exact)==int(x['exact_gene_count']) and len(exact|near)==int(x['within_one_gene_count']),'HIT_COUNT_MISMATCH:'+pid)
        g=e or recovered;st=classify(g,exact,near);need(st==x['status'],'STATUS_MISMATCH:'+pid);counts[group,st]+=1
        if not g:continue
        need(g in rb and rb[g]['status']=='reciprocal_unique','NOT_RECIPROCAL:'+pid)
        need(x['expected_gene_in_v19']==str(int(g in arch)),'HISTORICAL_MEMBERSHIP_MISMATCH:'+pid)
        coding=rb[g]['gene_type']=='protein-coding';dual=coding and arch.get(g)=='protein_coding'
        if e:
            need(p['current_gene_type']==rb[g]['gene_type'],'BIOTYPE_MISMATCH:'+pid)
            add('A00_BASELINE_ALL',g,pid)
            if coding:add('A01_BASELINE_CODING',g,pid)
            if coding and exact=={g}:add('A02_CODING_EXACT_UNIQUE',g,pid)
            if coding and st==STRICT:
                add('A03_CODING_STRICT_PROBE',g,pid)
                if dual:add('A04_DUAL_CODING_STRICT_PROBE',g,pid)
        if recovered and dual and st==STRICT:add('H01_HISTORY_DUAL_CODING_STRICT_PROBE',g,pid)
    # Separate expanded sensitivity: same strict criteria, with historical
    # recovery, including recovered probes for already present genes.
    for g,p in mappings['A04_DUAL_CODING_STRICT_PROBE']|mappings['H01_HISTORY_DUAL_CODING_STRICT_PROBE']:
        add('H02_EXPANDED_DUAL_CODING_STRICT_PROBE',g,p)
    return dict(panels),dict(mappings),counts

EXPECTED={'A00_BASELINE_ALL':20157,'A01_BASELINE_CODING':18180,'A03_CODING_STRICT_PROBE':15133,'A04_DUAL_CODING_STRICT_PROBE':15034,'H01_HISTORY_DUAL_CODING_STRICT_PROBE':249,'H02_EXPANDED_DUAL_CODING_STRICT_PROBE':15079,'R00_RNA_LITERAL_COMMON':47358,'R01_RNA_RECIPROCAL':31174,'R02_RNA_CODING':18501}

def build_panels(hp,rp):
    with open_bound(hp,HIST) as hz,open_bound(rp,R03) as rz:
        hs=json.loads(hz.read('SUMMARY.json'));rs=json.loads(rz.read('SUMMARY.json'))
        need(hs['status']=='PASS_REFERENCE_EVIDENCE_HOLD_SCIENTIFIC_LOCKS' and hs['errors']==0 and hs['parent_sha256']==R03[1],'HISTORICAL_STATUS')
        need(rs['status']=='PASS_TAXON_FILTERED_MAPPING_EVIDENCE_HOLD_SCIENTIFIC_LOCKS' and rs['errors']==0,'R03_STATUS')
        for name,z,s in [('historical',hz,hs),('R03',rz,rs)]:need(bh(z.read('SCRIPT.py'))==s['script_sha256'],'SCRIPT_HASH:'+name)
        for n,h in hs['public_evidence_sha256'].items():need(bh(hz.read(n))==h,'HISTORICAL_TABLE_HASH:'+n)
        b=json.loads(rz.read('CURRENT_HUMAN_GENE_BRIDGE.json'))
        need(bh(rz.read('PROBE_GENE_BRIDGE.tsv'))==b['probe_bridge_sha256'] and bh(rz.read('RNA_GENE_BRIDGE.tsv'))==b['rna_bridge_sha256'],'R03_TABLE_HASH')
        pb=keyed(zrows(rz,'PROBE_GENE_BRIDGE.tsv'),'probe_id');rb=keyed(zrows(rz,'RNA_GENE_BRIDGE.tsv'),'ensembl_literal');history=keyed(zrows(hz,'HISTORICAL_GENE_ID_EVIDENCE.tsv'),'old_entrez')
        arch={g:x['gene_types'] for g,x in keyed(zrows(hz,'PUBLIC_GENCODE_V19_GENE_IDS.tsv'),'ensembl_id').items()};sp=keyed(zrows(hz,'PROBE_REFERENCE_SPECIFICITY.tsv'),'probe_id')
        need(len(pb)==47265 and len(rb)==47358 and len(history)==7157 and len(arch)==63568,'UNIVERSE_COUNT_MISMATCH')
        panels,mappings,counts=panels_from_tables(pb,rb,history,arch,sp)
        need(all(len(panels.get(k,set()))==v for k,v in EXPECTED.items()),'REAL_PANEL_COUNT_MISMATCH')
        need(len(mappings['A04_DUAL_CODING_STRICT_PROBE'])==22406 and len(mappings['H01_HISTORY_DUAL_CODING_STRICT_PROBE'])==352,'STRICT_PROBE_COUNT_MISMATCH')
        summary=json.loads(hz.read('PROBE_SPECIFICITY_AUDIT.json'))
        need({(g,s):n for g,d in summary['status_counts'].items() for s,n in d.items()}==dict(counts),'STATUS_COUNTS_MISMATCH')
    return panels,mappings

def write_panels(dest,panels,mappings):
    tsv(dest/'PUBLIC_PANEL_GENES.tsv',['panel','human_ensembl_gene'],((k,g) for k in sorted(panels) for g in sorted(panels[k])))
    tsv(dest/'PUBLIC_PANEL_PROBES.tsv',['panel','human_ensembl_gene','probe_id'],((k,g,p) for k in sorted(mappings) for g,p in sorted(mappings[k])))
    a=[]
    for k in sorted(panels):
        probes=C.Counter(g for g,p in mappings.get(k,()))
        a.append((k,len(panels[k]),len(mappings[k]) if k in mappings else '',sum(n>1 for n in probes.values()) if k in mappings else ''))
    tsv(dest/'PANEL_COUNTS.tsv',['panel','human_genes','eligible_array_probes','genes_with_multiple_eligible_array_probes'],a)
    primary=panels['A04_DUAL_CODING_STRICT_PROBE'];hist=panels['H01_HISTORY_DUAL_CODING_STRICT_PROBE'];expanded=panels['H02_EXPANDED_DUAL_CODING_STRICT_PROBE']
    return {'panel_genes':{k:len(v) for k,v in sorted(panels.items())},'strict_history_new_vs_A04':len(hist-primary),'strict_history_new_vs_A00':len(hist-panels['A00_BASELINE_ALL']),'expanded_genes':len(expanded),'candidate_primary':'A04_DUAL_CODING_STRICT_PROBE','historical_expansion':'H02_EXPANDED_DUAL_CODING_STRICT_PROBE','probe_aggregation':'NOT_PERFORMED','scope':'public annotation evidence; no phenotype selection, no expression matrix, no final lock'}

# Read ONLY mapping artifacts from the established bridge output directory.
# Discovery by actual literal stable IDs; counts alone do not prove provenance.
def read_table(p):
    op=gzip.open if p.name.lower().endswith('.gz') else open
    sep=',' if p.name.lower().removesuffix('.gz').endswith('.csv') else '\t'
    with op(p,'rt',encoding='utf-8-sig',newline='') as f:
        r=csv.reader(f,delimiter=sep);head=next(r,[]);need(head and len(head)==len(set(head)),'BAD_HEADER')
        rows=[];total=0
        for row in r:
            total+=sum(len(x)+1 for x in row);need(total<=MAX_TABLE,'DECOMPRESSED_TABLE_CAP')
            need(len(row)==len(head),'BAD_ROW_WIDTH');rows.append(row);need(len(rows)<=500000,'ROW_CAP')
    return head,rows

def find_pair_columns(head,rows):
    if not rows:return []
    # only columns with all rows containing unversioned exact stable IDs
    hi=[i for i in range(len(head)) if HUMAN.fullmatch(rows[0][i]) and all(HUMAN.fullmatch(r[i]) for r in rows)]
    di=[i for i in range(len(head)) if DOG.fullmatch(rows[0][i]) and all(DOG.fullmatch(r[i]) for r in rows)]
    out=[]
    for h,d in itertools.product(hi,di):
        pairs={(r[h],r[d]) for r in rows}
        uh=len({a for a,b in pairs});ud=len({b for a,b in pairs})
        out.append({'human_column':head[h],'dog_column':head[d],'pairs':pairs,'rows':len(rows),'unique_pairs':len(pairs),'unique_human':uh,'unique_dog':ud,'one_to_one':len(rows)==len(pairs)==uh==ud})
    return out

def pairhash(pairs):return bh(''.join(f'{h}\t{d}\n' for h,d in sorted(pairs)).encode())
def inventory(repo,dest,expected=EXPECTED_PAIRS):
    root=repo/BRIDGE_DIR;script=repo/BRIDGE_SCRIPT
    info={'directory':BRIDGE_DIR,'directory_exists':root.is_dir(),'expected_historical_pair_count':expected,'historical_release_reported':'116','historical_dog_assembly_reported':'ROS_Cfam_1.0','historical_human_assembly_reported':'GRCh38.p14','expected_raw_mapping_sha256':RAW_SHA,'old_raw_mapping_sha256':OLD_RAW_SHA,'historical_script':{'relative_path':BRIDGE_SCRIPT,'exists':script.is_file()},'scope':'read-only inventory; no expression or survival data; no original bridge provenance lock'}
    if script.is_file() and not script.is_symlink() and script.stat().st_size<=MAX_TABLE:info['historical_script']['sha256']=sha(script)
    files=[];candidates=[];sets={};errors=[]
    if root.is_dir() and not root.is_symlink() and root.resolve().is_relative_to(repo.resolve()):
        for p in sorted(root.rglob('*')):
            if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(root.resolve()):continue
            rel=str(p.relative_to(repo));size=p.stat().st_size
            f={'path':rel,'bytes':size,'sha256':'','header':[],'rows':None,'status':'INVENTORY_ONLY'}
            if size>MAX_TABLE:f['status']='SIZE_CAP';files.append(f);continue
            f['sha256']=sha(p);f['matches_raw_sha256']=f['sha256']==RAW_SHA;f['matches_old_raw_sha256']=f['sha256']==OLD_RAW_SHA
            name=p.name.lower();is_table=name.endswith(('.tsv','.csv','.txt','.tsv.gz','.csv.gz','.txt.gz'))
            if is_table:
                try:
                    h,rows=read_table(p);f['header']=h;f['rows']=len(rows);f['status']='TABLE_READ'
                    for c in find_pair_columns(h,rows):
                        pairs=c.pop('pairs');dig=pairhash(pairs);eligible=c['one_to_one'] and c['rows']==expected
                        c.update({'path':rel,'file_sha256':f['sha256'],'canonical_pair_sha256':dig,'count_and_bijection_candidate':eligible});candidates.append(c)
                        if eligible:sets[dig]=pairs
                except Exception as e:
                    f['status']='TABLE_PARSE_HOLD';f['error_type']=type(e).__name__;errors.append(rel)
            files.append(f)
    info['files']=files;info['pair_column_candidates']=candidates;info['read_errors']=errors;info['distinct_expected_size_bijective_pair_sets']=len(sets)
    info['raw_mapping_exact_sha_matches']=[x['path'] for x in files if x.get('matches_raw_sha256')]
    # Even when one candidate exists, no claim of authenticated historical freeze.
    pairs=None
    if len(sets)==1:
        dig,pairs=next(iter(sets.items()));info.update({'status':'CANDIDATE_BIJECTIVE_EXPECTED_SIZE_HOLD_PROVENANCE','candidate_pair_sha256':dig,'candidate_files':[c['path'] for c in candidates if c['count_and_bijection_candidate'] and c['canonical_pair_sha256']==dig]})
    elif not root.is_dir():info['status']='HOLD_BRIDGE_DIRECTORY_MISSING'
    elif len(sets)>1:info['status']='HOLD_MULTIPLE_DISTINCT_CANDIDATE_PAIR_SETS'
    else:info['status']='HOLD_NO_EXPECTED_SIZE_EXPLICIT_STABLE_ID_PAIR_TABLE'
    write_json(dest/'HISTORICAL_BRIDGE_INVENTORY.json',info)
    return pairs,info

def intersect(dest,pairs,panels):
    d=dict(pairs);need(len(d)==len(pairs) and len(set(d.values()))==len(pairs),'NOT_BIJECTIVE')
    tsv(dest/'PUBLIC_CANDIDATE_ORTHOLOG_PAIRS.tsv',['human_ensembl_gene','dog_ensembl_gene'],sorted(pairs))
    hits={k:set(d)&v for k,v in panels.items()}
    tsv(dest/'PUBLIC_CANDIDATE_ORTHOLOG_INTERSECTIONS.tsv',['panel','human_ensembl_gene','dog_ensembl_gene'],((k,g,d[g]) for k in sorted(hits) for g in sorted(hits[k])))
    tsv(dest/'ORTHOLOG_INTERSECTION_COUNTS.tsv',['panel','human_panel_genes','candidate_pairs_in_panel','candidate_bridge_pairs'],((k,len(panels[k]),len(hits[k]),len(pairs)) for k in sorted(hits)))
    return {k:len(v) for k,v in sorted(hits.items())}

def run(a):
    a.output.mkdir(parents=True,exist_ok=True);dest=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output));print('RUN_DIR:',dest,flush=True)
    summary={'parent_sha256':{'historical':HIST[1],'R03':R03[1]},'script_sha256':sha(P.Path(__file__)),'feature_lock':'HOLD','identity_lock':'HOLD','endpoint_lock':'HOLD','orthology_lock':'HOLD','no_modeling':True,'no_network':True,'no_repository_writes':True,'steps':{}};errors=[]
    def fail(stage,e):
        summary['steps'][stage]='HOLD';errors.append({'stage':stage,'type':type(e).__name__,'message':str(e)[:250]});print('HOLD',stage,type(e).__name__,flush=True)
    panels=None
    try:
        panels,maps=build_panels(a.historical,a.r03);summary['panels']=write_panels(dest,panels,maps);summary['steps']['PUBLIC_PANEL_EVIDENCE']='PASS';print('PASS_PANEL_EVIDENCE',len(panels['A04_DUAL_CODING_STRICT_PROBE']),flush=True)
    except Exception as e:fail('PUBLIC_PANEL_EVIDENCE',e)
    if panels is not None:
        try:
            pairs,inf=inventory(a.repo,dest);summary['steps']['HISTORICAL_BRIDGE_INTAKE']=inf['status']
            if pairs is not None:
                summary['candidate_ortholog_intersections']=intersect(dest,pairs,panels);summary['steps']['ORTHOLOG_INTERSECTION']='PASS_CANDIDATE_EVIDENCE_HOLD_PROVENANCE'
            else:summary['steps']['ORTHOLOG_INTERSECTION']='HOLD_BRIDGE_NOT_IDENTIFIED'
        except Exception as e:fail('HISTORICAL_BRIDGE_INTAKE',e)
    summary['status']='PASS_PANEL_EVIDENCE_HOLD_SCIENTIFIC_LOCKS' if not errors and summary['steps'].get('PUBLIC_PANEL_EVIDENCE')=='PASS' else 'PARTIAL_OR_INVALID_EVIDENCE_HOLD_SCIENTIFIC_LOCKS'
    summary['errors']=len(errors);summary['evidence_sha256']={p.name:sha(p) for p in sorted(dest.iterdir()) if p.is_file()};write_json(dest/'SUMMARY.json',summary);write_json(dest/'ERRORS.json',errors);shutil.copyfile(P.Path(__file__),dest/'SCRIPT.py')
    zp=dest/(dest.name+'_review.zip')
    with zipfile.ZipFile(zp,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.iterdir()):
            if p.is_file() and p!=zp:z.write(p,p.name)
    print('STATUS:',summary['status']);print('BRIDGE:',summary['steps'].get('HISTORICAL_BRIDGE_INTAKE','NOT_RUN'));print('REVIEW_ZIP:',zp,flush=True)
    return 2 if errors or summary['steps'].get('ORTHOLOG_INTERSECTION')!='PASS_CANDIDATE_EVIDENCE_HOLD_PROVENANCE' else 0

class Tests(unittest.TestCase):
    def test_classifier(self):
        self.assertEqual(classify('A',{'A'},set()),STRICT);self.assertEqual(classify('A',{'A','B'},set()),'EXACT_OTHER_GENE_HIT');self.assertEqual(classify('A',{'A'},{'B'}),'ONE_SUBSTITUTION_OTHER_GENE_HIT');self.assertEqual(classify('A',{'B'},set()),'INTENDED_NOT_HIT')
    def test_pairs(self):
        h=['d','h','x'];r=[['ENSCAFG00000000001','ENSG00000000001','foo'],['ENSCAFG00000000002','ENSG00000000002','bar']];c=find_pair_columns(h,r);self.assertEqual(len(c),1);self.assertTrue(c[0]['one_to_one']);self.assertEqual(c[0]['human_column'],'h')
    def test_duplicates_and_nonbijection(self):
        r=[['ENSG00000000001','ENSCAFG00000000001'],['ENSG00000000001','ENSCAFG00000000002']];self.assertFalse(find_pair_columns(['h','d'],r)[0]['one_to_one']);self.assertFalse(find_pair_columns(['h','d'],[r[0],r[0]])[0]['one_to_one'])
    def test_versions_not_guessed(self):self.assertEqual(find_pair_columns(['h','d'],[['ENSG00000000001.1','ENSCAFG00000000001']]),[])
    def test_inventory_missing(self):
        with tempfile.TemporaryDirectory() as td:
            p=P.Path(td);pairs,s=inventory(p,p);self.assertIsNone(pairs);self.assertEqual(s['status'],'HOLD_BRIDGE_DIRECTORY_MISSING')
    def test_inventory_ambiguous(self):
        with tempfile.TemporaryDirectory() as td:
            p=P.Path(td);root=p/BRIDGE_DIR;root.mkdir(parents=True)
            for i in (1,2):(root/f'{i}.tsv').write_text(f'h\td\nENSG00000000001\tENSCAFG{i:011d}\n')
            pairs,s=inventory(p,p,expected=1);self.assertIsNone(pairs);self.assertEqual(s['distinct_expected_size_bijective_pair_sets'],2)
    def test_inventory_same_set_and_intersection(self):
        with tempfile.TemporaryDirectory() as td:
            p=P.Path(td);root=p/BRIDGE_DIR;root.mkdir(parents=True);a='ENSG00000000001';b='ENSCAFG00000000001';(root/'1.tsv').write_text(f'h\td\n{a}\t{b}\n');(root/'2.csv').write_text(f'd,h\n{b},{a}\n');pairs,s=inventory(p,p,expected=1);self.assertEqual(pairs,{(a,b)});self.assertEqual(s['distinct_expected_size_bijective_pair_sets'],1);self.assertEqual(intersect(p,pairs,{'X':{a},'Y':set()}),{'X':1,'Y':0});self.assertIn('HOLD_PROVENANCE',s['status'])
    def test_gzip_and_bad_table(self):
        with tempfile.TemporaryDirectory() as td:
            p=P.Path(td)/'a.tsv.gz'
            with gzip.open(p,'wt') as f:f.write('h\td\nENSG00000000001\tENSCAFG00000000001\n')
            self.assertEqual(len(read_table(p)[1]),1)
            q=P.Path(td)/'b.tsv';q.write_text('a\tb\n1\n');self.assertRaises(ValueError,read_table,q)
    def test_panel_separation(self):
        g='ENSG00000000001';h='ENSG00000000002';r={x:{'status':'reciprocal_unique','gene_type':'protein-coding'} for x in (g,h)};p={'p1':{'historical_entrez':'1','ensembl_candidate':g,'status':BASE,'current_gene_type':'protein-coding'},'p2':{'historical_entrez':'2','ensembl_candidate':'','status':'not_in_current_human_gene_info'}};hi={'2':{'mapping_status':HIST_OK,'ensembl_candidate':h}};arch={g:'protein_coding',h:'protein_coding'}
        sp={pid:{'r03_candidate':a,'history_candidate':b,'evidence_group':gr,'exact_gene_hits':a or b,'one_substitution_only_gene_hits':'','exact_gene_count':'1','within_one_gene_count':'1','status':STRICT,'expected_gene_in_v19':'1'} for pid,a,b,gr in [('p1',g,'','R03_BASELINE'),('p2','',h,'HISTORY_CANDIDATE')]}
        pan,mp,_=panels_from_tables(p,r,hi,arch,sp);self.assertEqual(pan['A04_DUAL_CODING_STRICT_PROBE'],{g});self.assertEqual(pan['H02_EXPANDED_DUAL_CODING_STRICT_PROBE'],{g,h});self.assertEqual(mp['A04_DUAL_CODING_STRICT_PROBE'],{(g,'p1')})

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--historical',type=P.Path,default=locate(HIST));ap.add_argument('--r03',type=P.Path,default=locate(R03));ap.add_argument('--repo',type=P.Path,default=REPO);ap.add_argument('--output',type=P.Path,default=P.Path.home()/'P6_ICGC_R28_PANEL_ORTHOLOGY_RECON_RUNS');ap.add_argument('--self-test',action='store_true');ap.add_argument('--check-parents',action='store_true');a=ap.parse_args()
    if a.self_test:return 0 if unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests)).wasSuccessful() else 1
    if a.check_parents:
        p,m=build_panels(a.historical,a.r03);print('PASS_PARENTS_AND_PANEL_EVIDENCE', {k:len(v) for k,v in sorted(p.items())});return 0
    return run(a)
if __name__=='__main__':sys.exit(main())
