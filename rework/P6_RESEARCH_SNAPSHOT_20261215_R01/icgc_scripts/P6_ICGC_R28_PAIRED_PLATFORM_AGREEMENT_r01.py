#!/usr/bin/env python3
"""P6 ICGC outcome-independent paired measurement agreement; no survival modeling.
Requires only Python 3 standard library. Fixed parent archives and local profile source.
Never writes to parent directories. Matrices checked against recorded SHA256 and feature identities.
"""
import argparse, collections as C, csv, datetime as dt, gzip, hashlib, io, json, math, operator, pathlib as P, random, statistics as S, sys, tempfile, unittest, zipfile
PREFIX='P6_ICGC_R28_PAIRED_PLATFORM_AGREEMENT'
PARENTS={
 'prep':('P6_ICGC_R28_HUMAN_COHORT_MATRIX_PREP_20261213T231914Z_zwsgoh4m_review.zip','2cd7b90b2d1a4ab9bc8ecc1b5d361a7a68a9be72a8ac0151220f58576dad3cec','P6_ICGC_R28_HUMAN_COHORT_MATRIX_PREP_RUNS'),
 'panel':('P6_ICGC_R28_PANEL_ORTHOLOGY_RECON_20261213T202912Z_ycgcherk_review.zip','4ce19f97c2b266faacc9d425088dbbc3d6a4d3f8f784a06aef667058cb6a99f1','P6_ICGC_R28_PANEL_ORTHOLOGY_RECON_RUNS'),
 'qc':('P6_ICGC_R28_FULL_EXPRESSION_QC_R02_REPAIR_20261213T150755Z_gpcyp0iy_review.zip','5cacc0d4535c4f05991a4541c4a5fc64d85951ce3e7d73fe27fa2eab598c14fd','P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS'),
 'provenance':('P6_ICGC_R28_ENDPOINT_PROVENANCE_GATE_20261213T152954Z_0hi0me4f_review.zip','a6fc03984e3f6984a4e580fd78aad87da186f088280e96a25222bd3b7de0490f','P6_ICGC_R28_ENDPOINT_PROVENANCE_RUNS')}
KEYS=('project','type','donor','sample','specimen','analysis','gene_model','platform','normalization','assembly')
STRAT=('project','type','platform','gene_model','normalization','assembly')
A04='A04_DUAL_CODING_STRICT_PROBE'; H02='H02_EXPANDED_DUAL_CODING_STRICT_PROBE'; R00='R00_RNA_LITERAL_COMMON'
N_PERM=1999; SEED=681340

def req(ok,code):
    if not ok: raise ValueError(code)
def hashfile(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def sha(b): return hashlib.sha256(b).hexdigest()
def dump(p,x):
    with p.open('x',encoding='utf-8') as f: json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def table(b):
    r=csv.DictReader(io.StringIO(b.decode('utf-8-sig')),delimiter='\t');a=list(r);req(r.fieldnames and len(set(r.fieldnames))==len(r.fieldnames) and all(None not in x and None not in x.values() for x in a),'TSV_SCHEMA');return a
def key(r,fields=KEYS): return tuple(r[k] for k in fields)
def locate(k):
    name,_,root=PARENTS[k];h=P.Path.home();p=[h/'Downloads'/name]+sorted((h/root).glob('*/'+name));return next((x for x in p if x.is_file()),p[0])
def load(a):
    ss={}
    for k,(_,h,_) in PARENTS.items():
        p=getattr(a,k);req(p.is_file() and hashfile(p)==h,'PARENT_'+k.upper())
        with zipfile.ZipFile(p) as z:
            req(z.testzip() is None and len(set(z.namelist()))==len(z.namelist()),'ZIP_'+k.upper());ss[k]=json.loads(z.read('SUMMARY.json'))
    with zipfile.ZipFile(a.prep) as z:
        s=ss['prep'];req(s['status']=='PASS_HUMAN_PREPARATION_EVIDENCE_HOLD_SCIENTIFIC_LOCKS' and not s['errors'],'PREP_STATUS')
        for k,h in s['evidence_sha256'].items():req(sha(z.read(k))==h,'PREP_EVIDENCE_HASH')
        m=json.loads(z.read('MATRIX_EVIDENCE.json'))
    with zipfile.ZipFile(a.panel) as z:
        genes=C.defaultdict(set);maps=C.defaultdict(lambda:C.defaultdict(list))
        for n in ['PUBLIC_PANEL_GENES.tsv','PUBLIC_PANEL_PROBES.tsv']:req(sha(z.read(n))==ss['panel']['evidence_sha256'][n],'PANEL_EVIDENCE_HASH')
        for r in table(z.read('PUBLIC_PANEL_GENES.tsv')):genes[r['panel']].add(r['human_ensembl_gene'])
        for r in table(z.read('PUBLIC_PANEL_PROBES.tsv')):
            if r['panel'] in {A04,H02}: maps[r['panel']][r['human_ensembl_gene']].append(r['probe_id'])
    req(len(genes[A04])==15034 and len(genes[H02])==15079 and genes[A04]<=genes[H02]<=genes[R00] and len(genes[R00])==47358,'PANEL_CONTENT')
    for panel in [A04,H02]:req(set(maps[panel])==genes[panel] and len([p for v in maps[panel].values() for p in v])==len(set(p for v in maps[panel].values() for p in v)),'PANEL_PROBE_MAP')
    with zipfile.ZipFile(a.qc) as z:
        strata={key(r,STRAT):r['stratum_id'] for r in json.loads(z.read('FEATURE_STRATA.json')) if r['subset']=='all'}
        with z.open('FEATURE_CATALOG.tsv.gz') as f,gzip.GzipFile(fileobj=f) as g,io.TextIOWrapper(g,encoding='utf-8') as t:
            probes={r['literal_feature_id'] for r in csv.DictReader(t,delimiter='\t') if r['stratum_id']=='S003' and r['groups_total']==r['groups_unique_valid_normalized']}
    req(len(probes)==47265 and set(strata.values())=={'S001','S003','S005','S007','S009','S011'},'QC_CATALOG')
    return ss,m,genes,maps,probes,strata

def pairs(rr):
    by=C.defaultdict(lambda:C.defaultdict(list))
    for r in rr:
        if r['project']=='PACA-AU' and r['primary_label']:by[r['donor']][r['type']].append(r)
    out=[]
    for d,b in sorted(by.items()):
        a=[(x,y) for x in b['exp_array'] for y in b['exp_seq'] if (x['sample'],x['specimen'])==(y['sample'],y['specimen'])]
        if not a:continue
        req(len(a)==1,'PAIR_NOT_UNIQUE');x,y=a[0]
        pdac=all(z['histology']=='Pancreatic Ductal Adenocarcinoma' and z['specimen_type']=='Primary tumour - solid tissue' for z in (x,y));out.append((x['profile_id'],y['profile_id'],pdac))
    return out

def load_profiles(a,ss,strata):
    p=a.profiles or a.provenance.parent/'LOCAL_PROFILE_EVIDENCE.json'
    if not p.is_file() and not a.profiles:
        candidates=sorted((P.Path.home()/PARENTS['provenance'][2]).glob('*/LOCAL_PROFILE_EVIDENCE.json'))
        p=next((q for q in candidates if hashfile(q)==ss['prep']['local_profiles_sha256']),p)
    req(p.is_file() and hashfile(p)==ss['prep']['local_profiles_sha256'],'PROFILE_SOURCE_HASH')
    # Deliberately discard all clinical outcome columns, before any analysis.
    wanted=set(KEYS)|{'primary_label','histology','specimen_type'}
    rr=sorted([{k:v for k,v in r.items() if k in wanted} for r in json.loads(p.read_bytes())],key=key)
    req(len(rr)==len({key(r) for r in rr})==736 and len({(r['project'],r['donor']) for r in rr})==610,'PROFILE_COUNTS')
    ids=C.defaultdict(set)
    for i,r in enumerate(rr,1):r['profile_id']='P%04d'%i;ids[strata[key(r,STRAT)]].add(r['profile_id'])
    pp=pairs(rr);req(len(pp)==71 and sum(x[2] for x in pp)==58 and len({x[0] for x in pp})==len({x[1] for x in pp})==71,'PAIR_COUNTS')
    return ids,pp

def matrix_rows(path,info,features,ids,rna=False,keep=None):
    req(path.is_file() and path.stat().st_size==info['bytes'] and hashfile(path)==info['sha256'],'MATRIX_BYTES_OR_HASH')
    seen=set()
    with gzip.open(path,'rt',encoding='utf-8',newline='') as f:
        head=f.readline().rstrip('\r\n').split('\t');req(head==['profile_id']+sorted(features) and len(features)==info['features'],'MATRIX_HEADER')
        for line in f:
            v=line.rstrip('\r\n').split('\t');req(len(v)==len(head) and v[0] in ids and v[0] not in seen,'MATRIX_ROW_ID_WIDTH');seen.add(v[0]);vals=list(map(float,v[1:]));req(all(math.isfinite(x) and (not rna or x>=0) for x in vals),'MATRIX_VALUE');yield v[0],vals
    req(seen==ids and len(seen)==info['rows'],'MATRIX_ROW_SET')

def audit_matrices(a,meta,genes,maps,probes,ids,pp):
    root=a.matrix_dir or a.prep.parent/'LOCAL_MATRICES'
    if not root.is_dir() and not a.matrix_dir:root=P.Path.home()/PARENTS['prep'][2]/PARENTS['prep'][0].removesuffix('_review.zip')/'LOCAL_MATRICES'
    infos={r['name']:r for r in meta['matrices']};req(len(infos)==8,'MATRIX_COUNT')
    labels={p:'S003_'+p+'_MEDIAN_LOG2_PROBES' for p in [A04,H02]};expected={'S'+x+'_LITERAL_NORMALIZED' for x in ['001','003','005','007','009','011']}|set(labels.values());req(set(infos)==expected,'MATRIX_NAMES')
    raw='S003_LITERAL_NORMALIZED';indices={p:i for i,p in enumerate(sorted(probes))};groups={k:[[indices[p] for p in maps[k][g]] for g in sorted(genes[k])] for k in labels}
    # Recompute all 269 rows of both array panels from literal probes; match by profile ID, not file position.
    arrays={};paired_array={x[0] for x in pp};paired_rna={x[1] for x in pp};result={};rna_rows={}
    for panel,label in labels.items():
        arrays[panel]=dict(matrix_rows(root/(label+'.tsv.gz'),infos[label],genes[panel],ids['S003']))
    n=0
    for pid,vals in matrix_rows(root/(raw+'.tsv.gz'),infos[raw],probes,ids['S003']):
        for k in labels:
            req(all(S.median(vals[i] for i in ix)==y for ix,y in zip(groups[k],arrays[k][pid])),'ARRAY_MEDIAN_MISMATCH')
        n+=1
    for k in labels:arrays[k]={p:v for p,v in arrays[k].items() if p in paired_array}
    rna_idx={g:i for i,g in enumerate(sorted(genes[R00]))};rna_order={k:[rna_idx[g] for g in sorted(genes[k])] for k in labels}
    for label in sorted(expected-{raw,*labels.values()}):
        st=label[:4];count=0;zero=0;values=0
        for pid,v in matrix_rows(root/(label+'.tsv.gz'),infos[label],genes[R00],ids[st],rna=True):
            count+=1;zero+=sum(x==0 for x in v);values+=len(v)
            if st=='S005' and pid in paired_rna:rna_rows[pid]={k:[v[i] for i in ix] for k,ix in rna_order.items()}
        result[st]={'profiles':count,'zero_fraction':zero/values}
    req(set(rna_rows)==paired_rna,'PAIRED_RNA_ROWS')
    return arrays,rna_rows,{'matrices_verified':8,'array_rows_recomputed_both_panels':n,'array_cells_recomputed':n*(len(genes[A04])+len(genes[H02])),'RNA_stratum_QC':result,'matrix_SHA256':{k:v['sha256'] for k,v in infos.items()}}

def ranks(v):
    order=sorted(range(len(v)),key=v.__getitem__);r=[0.]*len(v);i=0
    while i<len(order):
        j=i+1
        while j<len(order) and v[order[j]]==v[order[i]]:j+=1
        mid=(i+j-1)/2.
        for q in order[i:j]:r[q]=mid
        i=j
    return r

def unit(v):
    m=S.mean(v);w=[x-m for x in v];norm=math.sqrt(sum(x*x for x in w));return [x/norm for x in w] if norm else None

def dot(x,y): return max(-1.,min(1.,sum(map(operator.mul,x,y))))
def describe(v):
    if not v:return {'n':0}
    v=sorted(v);n=len(v)
    def quant(p):
        i=(n-1)*p;j=int(i);return v[j]+(i-j)*(v[min(j+1,n-1)]-v[j])
    return {'n':n,'mean':S.mean(v),'median':S.median(v),'q05':quant(.05),'q25':quant(.25),'q75':quant(.75),'q95':quant(.95)}
def rank_unit(rows,center_genes=False):
    r=[ranks(x) for x in rows]
    if center_genes:
        # Group-specific transductive centering, purely descriptive, not a prediction transform.
        mean=[sum(c)/len(r) for c in zip(*r)];r=[[v-m for v,m in zip(x,mean)] for x in r]
    u=[unit(x) for x in r];req(all(x is not None for x in u),'CONSTANT_SAMPLE_RANKS');return u

def compare_matrix(m,nperm=N_PERM,seed=SEED):
    n=len(m);req(n>=3 and all(len(r)==n for r in m),'PAIR_MATRIX_SHAPE');d=[m[i][i] for i in range(n)];off=[m[i][j] for i in range(n) for j in range(n) if i!=j];obs=S.mean(d);rng=random.Random(seed);p=list(range(n));null=[]
    for _ in range(nperm):rng.shuffle(p);null.append(sum(m[i][p[i]] for i in range(n))/n)
    def retrieve(rows):
        ranks_=[];top1=0.;top5=0.
        for i,r in enumerate(rows):
            x=r[i];better=sum(v>x+1e-12 for v in r);ties=sum(abs(v-x)<=1e-12 for v in r);ranks_.append(better+(ties+1)/2);top1+=min(max(1-better,0),ties)/ties;top5+=min(max(5-better,0),ties)/ties
        return {'top1_fraction_tie_averaged':top1/n,'top5_fraction_tie_averaged':top5/n,'matched_rank':describe(ranks_)}
    return {'matched':describe(d),'unmatched':describe(off),'mean_matched_minus_unmatched':obs-S.mean(off),'permutation_mean_matched':describe(null),'one_sided_random_label_p':(1+sum(x>=obs-1e-12 for x in null))/(nperm+1),'permutations':nperm,'seed':seed,'array_to_rna_retrieval':retrieve(m),'rna_to_array_retrieval':retrieve(list(zip(*m)))}

def concordance(arr,rna,pp):
    result={}
    for panel in [A04,H02]:
        result[panel]={}
        for subgroup in ['ALL_PRIMARY_71','PDAC_58']:
            chosen=[x for x in pp if subgroup=='ALL_PRIMARY_71' or x[2]];a=[arr[panel][x[0]] for x in chosen];b=[rna[x[1]][panel] for x in chosen];n=len(a);g=len(a[0]);res={'pairs':n,'genes':g}
            for center in [False,True]:
                au=rank_unit(a,center);bu=rank_unit(b,center);m=[[dot(x,y) for y in bu] for x in au];res['gene_mean_centered_sample_ranks' if center else 'sample_spearman']=compare_matrix(m);del au,bu,m
            cc=[];constants=0
            for ca,cb in zip(zip(*a),zip(*b)):
                u=unit(ranks(ca));v=unit(ranks(cb))
                if u is None or v is None:constants+=1
                else:cc.append(dot(u,v))
            res['per_gene_across_matched_donors_spearman']=describe(cc);res['genes_undefined_constant_one_or_both']=constants;result[panel][subgroup]=res;print('AGREEMENT',panel,subgroup,'PASS',flush=True)
    return result

class Tests(unittest.TestCase):
    def test_ranks(self): self.assertEqual(ranks([4,1,1,9]),[2.,.5,.5,3.])
    def test_spearman(self): self.assertAlmostEqual(dot(unit(ranks([1,2,3])),unit(ranks([3,2,1]))),-1.)
    def test_constant(self): self.assertIsNone(unit([1,1,1]))
    def test_permutation(self):
        r=compare_matrix([[1,0,0],[0,1,0],[0,0,1]],99);self.assertEqual(r['mean_matched_minus_unmatched'],1);self.assertEqual(r['array_to_rna_retrieval']['top1_fraction_tie_averaged'],1);self.assertEqual(r,compare_matrix([[1,0,0],[0,1,0],[0,0,1]],99))
    def test_ties(self):
        r=compare_matrix([[1]*3 for _ in range(3)],9);self.assertAlmostEqual(r['array_to_rna_retrieval']['top1_fraction_tie_averaged'],1/3);self.assertEqual(r['one_sided_random_label_p'],1.)
    def test_pair_selection(self):
        x=dict(project='PACA-AU',primary_label=True,donor='D',sample='S',specimen='T',type='exp_array',profile_id='A',histology='Pancreatic Ductal Adenocarcinoma',specimen_type='Primary tumour - solid tissue');y=dict(x,type='exp_seq',profile_id='B');self.assertEqual(pairs([x,y]),[('A','B',True)]);self.assertEqual(pairs([x,dict(y,sample='Q')]),[]);self.assertRaises(ValueError,pairs,[x,y,dict(y,profile_id='C')])
    def test_matrix(self):
        with tempfile.TemporaryDirectory() as t:
            p=P.Path(t)/'x.gz';p.write_bytes(gzip.compress(b'profile_id\tG\nP1\t1\n'));i=dict(bytes=p.stat().st_size,sha256=hashfile(p),rows=1,features=1);self.assertEqual(list(matrix_rows(p,i,{'G'},{'P1'},True)),[('P1',[1.])]);self.assertRaises(ValueError,lambda:list(matrix_rows(p,i,{'G'},{'P2'})))
    def test_center(self):
        u=rank_unit([[1,2,3],[3,1,2],[2,3,1]],True);self.assertEqual(len(u),3);self.assertAlmostEqual(dot(u[0],u[0]),1.)
    def test_negative_rna(self):
        with tempfile.TemporaryDirectory() as t:
            p=P.Path(t)/'x.gz';p.write_bytes(gzip.compress(b'profile_id\tG\nP1\t-1\n'));i=dict(bytes=p.stat().st_size,sha256=hashfile(p),rows=1,features=1);self.assertRaises(ValueError,lambda:list(matrix_rows(p,i,{'G'},{'P1'},True)))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for k in PARENTS:ap.add_argument('--'+k,type=P.Path,default=locate(k))
    ap.add_argument('--matrix-dir',type=P.Path);ap.add_argument('--profiles',type=P.Path);ap.add_argument('--self-test',action='store_true');ap.add_argument('--output',type=P.Path,default=P.Path.home()/(PREFIX+'_RUNS'));a=ap.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
        if not r.wasSuccessful():return 1
        if all(getattr(a,k).is_file() for k in PARENTS):load(a);print('REAL_PARENT_CATALOG PASS')
        else:print('REAL_PARENT_CATALOG NOT_RUN')
        return 0
    a.output.mkdir(parents=True,exist_ok=True);run=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output));print('RUN_DIR:',run,flush=True)
    status={'status':'HOLD','parent_sha256':{k:v[1] for k,v in PARENTS.items()},'script_sha256':hashfile(P.Path(__file__)),'endpoint_lock':'HOLD','independence_lock':'HOLD','orthology_lock':'HOLD','no_survival_modeling':True,'no_network':True,'steps':{}};err=[];step='INPUTS'
    (run/'SCRIPT.py').write_bytes(P.Path(__file__).read_bytes())
    try:
        ss,m,genes,maps,probes,strata=load(a);status['steps'][step]='PASS';step='PAIR_REGISTRY';ids,pp=load_profiles(a,ss,strata);status['steps'][step]='PASS';step='MATRIX_INTEGRITY';arr,rna,qc=audit_matrices(a,m,genes,maps,probes,ids,pp);dump(run/'MATRIX_INTEGRITY.json',qc);status['steps'][step]='PASS';print('MATRIX_INTEGRITY PASS',flush=True);step='PAIRED_AGREEMENT';res=concordance(arr,rna,pp);dump(run/'PAIRED_AGREEMENT.json',{'results':res,'primary_descriptive_panel':'A04','primary_descriptive_group':'ALL_PRIMARY_71','sensitivity':['PDAC_58','H02'],'warning':'No survival outcomes used; rank-centered analysis is transductive descriptive only; permutation tests are nominal and assume exchangeability, not proof of clinical transportability; multiple related analyses not independent.'});status['steps'][step]='PASS';status['status']='PASS_OUTCOME_INDEPENDENT_PAIRED_EVIDENCE_HOLD_SURVIVAL_LOCKS'
    except Exception as e:
        status['steps'][step]='HOLD';msg=str(e);err.append({'step':step,'type':type(e).__name__,'code':msg if msg.isupper() and len(msg)<100 and msg.replace('_','').isalnum() else 'SEE_LOCAL_ERRORS'});(run/'LOCAL_ERRORS.txt').write_text(repr(e));print(step,'HOLD',err[-1]['code'],flush=True)
    status['errors']=len(err);status['evidence_sha256']={p.name:hashfile(p) for p in run.glob('*.json')};dump(run/'SUMMARY.json',status);dump(run/'ERRORS.json',err);zpath=run/(run.name+'_review.zip')
    with zipfile.ZipFile(zpath,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n in ['SCRIPT.py','SUMMARY.json','ERRORS.json','MATRIX_INTEGRITY.json','PAIRED_AGREEMENT.json']:
            if (run/n).is_file():z.write(run/n,n)
    print('REVIEW_ZIP:',zpath,flush=True);print('STATUS:',status['status'],flush=True);return 2 if err else 0
if __name__=='__main__':sys.exit(main())
