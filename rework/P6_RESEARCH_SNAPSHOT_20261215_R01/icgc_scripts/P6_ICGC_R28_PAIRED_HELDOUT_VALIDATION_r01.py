#!/usr/bin/env python3
"""Outcome-independent, post-R01 held-out paired-platform diagnostics.
Standard library only. No survival labels/models/network. The published processed
matrices are fixed, so this is conditional held-out validation of the new transform,
not end-to-end prospective validation. No change to any historical artifact.
"""
import argparse, collections as C, datetime as dt, hashlib, json, math, pathlib as P
import random, statistics as S, sys, tempfile, types, unittest, zipfile, operator

PREFIX='P6_ICGC_R28_PAIRED_HELDOUT_VALIDATION'
AGREEMENT=('P6_ICGC_R28_PAIRED_PLATFORM_AGREEMENT_20261213T233017Z_q34tyhp__review.zip','675d236889c663d0777f9a38a46af0b1ff117c5b3f0015a2131d81fbfa60e786','P6_ICGC_R28_PAIRED_PLATFORM_AGREEMENT_RUNS')
SOURCE_SHA='10563bc352fb9aa82e44c87a78b850db8e307f32a8819012351eff2163f5070b'
PARENTS={
 'prep':('P6_ICGC_R28_HUMAN_COHORT_MATRIX_PREP_20261213T231914Z_zwsgoh4m_review.zip','2cd7b90b2d1a4ab9bc8ecc1b5d361a7a68a9be72a8ac0151220f58576dad3cec','P6_ICGC_R28_HUMAN_COHORT_MATRIX_PREP_RUNS'),
 'panel':('P6_ICGC_R28_PANEL_ORTHOLOGY_RECON_20261213T202912Z_ycgcherk_review.zip','4ce19f97c2b266faacc9d425088dbbc3d6a4d3f8f784a06aef667058cb6a99f1','P6_ICGC_R28_PANEL_ORTHOLOGY_RECON_RUNS'),
 'qc':('P6_ICGC_R28_FULL_EXPRESSION_QC_R02_REPAIR_20261213T150755Z_gpcyp0iy_review.zip','5cacc0d4535c4f05991a4541c4a5fc64d85951ce3e7d73fe27fa2eab598c14fd','P6_ICGC_R28_FULL_EXPRESSION_QC_RUNS'),
 'provenance':('P6_ICGC_R28_ENDPOINT_PROVENANCE_GATE_20261213T152954Z_0hi0me4f_review.zip','a6fc03984e3f6984a4e580fd78aad87da186f088280e96a25222bd3b7de0490f','P6_ICGC_R28_ENDPOINT_PROVENANCE_RUNS')}
A04='A04_DUAL_CODING_STRICT_PROBE'; H02='H02_EXPANDED_DUAL_CODING_STRICT_PROBE'
SEEDS=(681341,681342,681343); K=5; N_PERM=1999; N_RANDOM=20; N_SELECT=1000

def req(ok,code):
    if not ok: raise ValueError(code)
def hashfile(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(p,obj):
    with p.open('x',encoding='utf-8') as f:json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
def locate(spec):
    n,h,d=spec;home=P.Path.home();c=[home/'Downloads'/n]+sorted((home/d).glob('*/'+n));return next((p for p in c if p.is_file() and hashfile(p)==h),c[0])
def read_agreement(a):
    req(a.agreement.is_file() and hashfile(a.agreement)==AGREEMENT[1],'AGREEMENT_PARENT_HASH')
    with zipfile.ZipFile(a.agreement) as z:
        req(z.testzip() is None and len(set(z.namelist()))==len(z.namelist()),'AGREEMENT_ZIP')
        s=json.loads(z.read('SUMMARY.json'));req(s['status']=='PASS_OUTCOME_INDEPENDENT_PAIRED_EVIDENCE_HOLD_SURVIVAL_LOCKS' and s['errors']==0 and json.loads(z.read('ERRORS.json'))==[],'AGREEMENT_STATUS')
        req(s['parent_sha256']=={k:v[1] for k,v in PARENTS.items()},'AGREEMENT_LINEAGE')
        for n,h in s['evidence_sha256'].items():req(sha(z.read(n))==h,'AGREEMENT_EVIDENCE_HASH')
        source=z.read('SCRIPT.py');req(sha(source)==SOURCE_SHA==s['script_sha256'],'AGREEMENT_SCRIPT_HASH')
        qc=json.loads(z.read('MATRIX_INTEGRITY.json'));res=json.loads(z.read('PAIRED_AGREEMENT.json'))
    # Execute ONLY the exact previously supplied and SHA-256-verified local code.
    # No extraction to arbitrary paths; this module's main() is not invoked.
    old=types.ModuleType('_p6_verified_agreement');old.__file__=str(a.agreement)+'!SCRIPT.py';exec(compile(source,old.__file__,'exec'),old.__dict__)
    req(old.PARENTS==PARENTS,'BASE_PARENT_CONTRACT')
    return old,qc,res

def load_inputs(a):
    old,qc,res=read_agreement(a);ss,m,genes,maps,probes,strata=old.load(a)
    req(qc['matrices_verified']==8 and qc['array_cells_recomputed']==8100397,'PREVIOUS_MATRIX_QC')
    req(qc['matrix_SHA256']=={r['name']:r['sha256'] for r in m['matrices']},'MATRIX_LINEAGE')
    return old,ss,m,genes,maps,probes,strata,res

def load_pair_matrices(a,old,ss,m,genes,strata):
    ids,pp=old.load_profiles(a,ss,strata)
    root=a.matrix_dir or a.prep.parent/'LOCAL_MATRICES'
    if not root.is_dir() and not a.matrix_dir:root=P.Path.home()/PARENTS['prep'][2]/PARENTS['prep'][0].removesuffix('_review.zip')/'LOCAL_MATRICES'
    infos={r['name']:r for r in m['matrices']};aids={x[0] for x in pp};bids={x[1] for x in pp};arr={};rna={}
    for panel in (A04,H02):
        label='S003_'+panel+'_MEDIAN_LOG2_PROBES';arr[panel]={p:v for p,v in old.matrix_rows(root/(label+'.tsv.gz'),infos[label],genes[panel],ids['S003']) if p in aids}
        req(set(arr[panel])==aids,'ARRAY_PAIR_ROWS')
    label='S005_LITERAL_NORMALIZED';index={g:i for i,g in enumerate(sorted(genes[old.R00]))};order={p:[index[g] for g in sorted(genes[p])] for p in (A04,H02)}
    for pid,v in old.matrix_rows(root/(label+'.tsv.gz'),infos[label],genes[old.R00],ids['S005'],rna=True):
        if pid in bids:rna[pid]={k:[v[i] for i in ix] for k,ix in order.items()}
    req(set(rna)==bids,'RNA_PAIR_ROWS');return pp,arr,rna

def mean(v):return sum(v)/len(v)
def unit(v):
    m=mean(v);w=[x-m for x in v];norm=math.sqrt(sum(x*x for x in w));return [x/norm for x in w] if norm else None
def dot(a,b):return max(-1.,min(1.,sum(map(operator.mul,a,b))))
def center(train,rows):
    req(len(train)>0 and len(rows)>0,'EMPTY_CENTER')
    mu=[sum(c)/len(train) for c in zip(*train)];return [unit([x-y for x,y in zip(r,mu)]) for r in rows]
def split_folds(flags,seed,k=K):
    req(len(flags)>=2*k,'TOO_FEW_PAIRS');rng=random.Random(seed);out=[[] for _ in range(k)]
    # Fixed donor-level partitions; stratify on the already defined PDAC flag.
    for flag in (True,False):
        ii=[i for i,x in enumerate(flags) if x==flag];rng.shuffle(ii)
        for j,i in enumerate(ii):out[j%k].append(i)
    out=[sorted(x) for x in out];req(sorted(i for f in out for i in f)==list(range(len(flags))) and min(map(len,out))>=2,'FOLD_PARTITION');return out

def similarity(a,b):
    req(all(x is not None for x in a+b),'CONSTANT_SAMPLE_AFTER_TRANSFORM');return [[dot(x,y) for y in b] for x in a]
def retrieval(m):
    # True pair on diagonal. Tie-averaged top-k and ranks. Margins are per query.
    result=[]
    for i,r in enumerate(m):
        x=r[i];other=[y for j,y in enumerate(r) if j!=i];better=sum(v>x+1e-12 for v in r);ties=sum(abs(v-x)<=1e-12 for v in r)
        result.append({'top1':min(max(1-better,0),ties)/ties,'top5':min(max(5-better,0),ties)/ties,'rank':better+(ties+1)/2,'margin':x-max(other),'matched':x,'matched_minus_mean_other':x-mean(other)})
    return result

def aggregate(old,folds,matrices):
    dirs={'array_to_rna':[],'rna_to_array':[]};d=[];off=[];per=[]
    for idx,m in zip(folds,matrices):
        n=len(idx);r=retrieval(m);c=retrieval(list(zip(*m)));dirs['array_to_rna'].extend(r);dirs['rna_to_array'].extend(c);d.extend(m[i][i] for i in range(n));off.extend(m[i][j] for i in range(n) for j in range(n) if i!=j)
        per.append({'gallery_n':n,'matched_mean':mean([m[i][i] for i in range(n)]),'unmatched_mean':mean([m[i][j] for i in range(n) for j in range(n) if i!=j]),'array_to_rna_top1':sum(x['top1'] for x in r)/n,'rna_to_array_top1':sum(x['top1'] for x in c)/n})
    n=len(d);out={'queries_per_direction':n,'matched':old.describe(d),'unmatched_within_fold':old.describe(off),'folds':per,'chance_top1_uniform_gallery':len(folds)/n}
    for k,v in dirs.items():
        out[k]={'top1_equivalent_count':sum(x['top1'] for x in v),'top1_fraction':mean([x['top1'] for x in v]),'top5_fraction':mean([x['top5'] for x in v]),'rank':old.describe([x['rank'] for x in v]),'margin':old.describe([x['margin'] for x in v]),'matched_minus_mean_other':old.describe([x['matched_minus_mean_other'] for x in v])}
    return out

def perm_test(old,folds,flags,raw,ctr,seed,blocked,nperm=N_PERM):
    # Fixed partitions and means are invariant to reassignment of held-out labels.
    # Stratified variant preserves coarse PDAC/non-PDAC strata within each fold.
    n=sum(map(len,folds));blocks=[]
    for idx in folds:
        blocks.append([[j for j,i in enumerate(idx) if flags[i]==f] for f in (True,False)] if blocked else [list(range(len(idx)))])
    obs=[sum(m[i][i] for m in mm for i in range(len(m)))/n for mm in (raw,ctr)];obs.append(obs[1]-obs[0]);null=[[],[],[]];rng=random.Random(seed)
    for _ in range(nperm):
        v=[0.,0.]
        for k,bb in enumerate(blocks):
            p=list(range(len(folds[k])))
            for b in bb:
                q=b[:];rng.shuffle(q)
                for i,j in zip(b,q):p[i]=j
            for t,mm in enumerate((raw,ctr)):v[t]+=sum(mm[k][i][j] for i,j in enumerate(p))
        v=[x/n for x in v];v.append(v[1]-v[0])
        for a,x in zip(null,v):a.append(x)
    return {'permutations':nperm,'seed':seed,'blocked_by_PDac_flag':blocked,'singleton_block_queries':sum(len(b)==1 for bb in blocks for b in bb),'results':{k:{'observed':o,'null':old.describe(x),'p_one_sided_nominal':(1+sum(y>=o-1e-12 for y in x))/(nperm+1)} for k,o,x in zip(('raw_mean_matched','centered_mean_matched','centered_minus_raw_mean_matched'),obs,null)}}

def gene_rhos(old,a,b,indices):
    # Across-donor, per-gene Spearman. Undefined constant genes are explicit.
    aa=[a[i] for i in indices];bb=[b[i] for i in indices];out=[]
    for x,y in zip(zip(*aa),zip(*bb)):
        u=unit(old.ranks(x));v=unit(old.ranks(y));out.append(None if u is None or v is None else dot(u,v))
    return out

def gene_selection(old,a,b,folds,seed,nselect=N_SELECT,nrandom=N_RANDOM):
    report=[];top_sets=[];rng=random.Random(seed)
    for idx in folds:
        train=sorted(set(range(len(a)))-set(idx));tr=gene_rhos(old,a,b,train);te=gene_rhos(old,a,b,idx);eligible=[i for i,v in enumerate(tr) if v is not None]
        req(len(eligible)>=2*nselect,'TOO_FEW_DEFINED_GENES_FOR_SELECTION');order=sorted(eligible,key=lambda i:(tr[i],i));top=order[-nselect:];bottom=order[:nselect];top_sets.append(set(top))
        def score(jj):
            vals=[te[i] for i in jj if te[i] is not None];return {'selected':len(jj),'test_defined':len(vals),'train':old.describe([tr[i] for i in jj]),'test':old.describe(vals)}
        draws=[score(rng.sample(eligible,nselect)) for _ in range(nrandom)];both=[i for i in eligible if te[i] is not None];u=unit(old.ranks([tr[i] for i in both])) if both else None;v=unit(old.ranks([te[i] for i in both])) if both else None
        # If every test correlation in this fold is undefined, no ranking estimate.
        report.append({'train_n':len(train),'test_n':len(idx),'train_defined':len(eligible),'test_defined_all':sum(v is not None for v in te),'train_test_gene_rho_rank_agreement':None if u is None or v is None else dot(u,v),'top_training_reliability':score(top),'bottom_training_reliability':score(bottom),'all_training_defined':score(eligible),'uniform_random_draws_test_medians':old.describe([r['test']['median'] for r in draws if r['test_defined']]),'uniform_random_draws_test_defined':old.describe([r['test_defined'] for r in draws])})
    return {'selected_per_tail':nselect,'random_draws_per_fold':nrandom,'seed':seed,'folds':report,'top_panel_jaccard_across_folds':old.describe([len(x&y)/len(x|y) for i,x in enumerate(top_sets) for y in top_sets[i+1:]]),'warning':'Exploratory post-R01 analysis; no clinical outcomes or independent-gene p-values. Training sets overlap; fold estimates not independent. No gene list is locked for survival modeling.'}

def analyze(old,pp,arr,rna):
    out={};local=[];flags=[x[2] for x in pp]
    for seed in SEEDS:
        full=split_folds(flags,seed);out[str(seed)]={}
        for panel,group in [(A04,'ALL_PRIMARY_71'),(A04,'PDAC_58'),(H02,'ALL_PRIMARY_71'),(H02,'PDAC_58')]:
            # Reuse the same donor partitions for all panels and the PDAC subset.
            choose=[i for i,x in enumerate(flags) if group=='ALL_PRIMARY_71' or x];remap={j:i for i,j in enumerate(choose)};folds=[[remap[j] for j in f if j in remap] for f in full];req(min(map(len,folds))>=2,'SUBGROUP_FOLD_SIZE')
            pa=[pp[j] for j in choose];ff=[x[2] for x in pa];a=[arr[panel][x[0]] for x in pa];b=[rna[x[1]][panel] for x in pa]
            ar=[old.ranks(x) for x in a];br=[old.ranks(x) for x in b];au=[unit(x) for x in ar];bu=[unit(x) for x in br];raw=[];ctr=[]
            for idx in folds:
                tr=sorted(set(range(len(pa)))-set(idx));req(not set(tr)&set(idx) and len(tr)+len(idx)==len(pa),'TRAIN_TEST_OVERLAP')
                r=similarity([au[i] for i in idx],[bu[i] for i in idx]);c=similarity(center([ar[i] for i in tr],[ar[i] for i in idx]),center([br[i] for i in tr],[br[i] for i in idx]));raw.append(r);ctr.append(c)
                # Only LOCAL output, not part of review ZIP.
                for method,mat in [('raw',r),('train_centered',c)]:
                    aa=retrieval(mat);bb=retrieval(list(zip(*mat)))
                    for j,i in enumerate(idx):local.append({'seed':seed,'panel':panel,'group':group,'method':method,'array_profile':pa[i][0],'rna_profile':pa[i][1],'gallery_size':len(idx),'array_query':aa[j],'rna_query':bb[j]})
            res={'folds_n':[len(x) for x in folds],'fold_assignment_sha256':sha(json.dumps([[pa[j][:2] for j in f] for f in folds],separators=(',',':')).encode()),'genes':len(a[0]),'raw':aggregate(old,folds,raw),'train_centered':aggregate(old,folds,ctr),'permutation_unrestricted':perm_test(old,folds,ff,raw,ctr,seed+1000,False)}
            if group=='ALL_PRIMARY_71':res['permutation_PDac_flag_blocked']=perm_test(old,folds,ff,raw,ctr,seed+1000,True)
            # A difference in matched mean correlation is not a measure of retrieval improvement.
            res['delta_top1_centered_minus_raw']={k:res['train_centered'][k]['top1_fraction']-res['raw'][k]['top1_fraction'] for k in ('array_to_rna','rna_to_array')}
            if seed==SEEDS[0] and panel==A04:res['exploratory_gene_reliability']=gene_selection(old,a,b,folds,seed+2000)
            out[str(seed)][panel+'__'+group]=res;print('HELDOUT',seed,panel,group,'PASS',flush=True)
    return out,local

class Tests(unittest.TestCase):
    def test_partition(self):
        f=[True]*58+[False]*13;x=split_folds(f,SEEDS[0]);self.assertEqual(sorted(i for v in x for i in v),list(range(71)));self.assertEqual(x,split_folds(f,SEEDS[0]));self.assertTrue(all(11<=sum(f[i] for i in t)<=12 for t in x))
    def test_center_only_train(self):
        train=[[1,3,2],[2,3,1]];r=[[3,1,2]];v=center(train,r)[0];self.assertEqual(v,center(train,r+[[1000,3,8]])[0]);self.assertEqual(v,unit([1.5,-2,.5]))
    def test_ties(self):
        r=retrieval([[1.,1.,1.]]*3);self.assertTrue(all(x['top1']==1/3 and x['rank']==2 for x in r))
    def test_rank_margin(self):
        r=retrieval([[.7,.8],[.1,.5]]);self.assertEqual(r[0]['top1'],0);self.assertEqual(r[1]['top1'],1);self.assertAlmostEqual(r[0]['margin'],-.1)
    def test_similarity(self):self.assertAlmostEqual(similarity([unit([1,2,3])],[unit([3,2,1])])[0][0],-1.)
    def test_constant(self):self.assertIsNone(unit([1,1,1]));self.assertRaises(ValueError,similarity,[None],[unit([1,2,3])])
    def test_grouping(self):
        flags=[True]*58+[False]*13;f=split_folds(flags,SEEDS[0]);self.assertEqual(sum(sum(flags[i] for i in x) for x in f),58)
    def test_perm_and_aggregate(self):
        fake=types.SimpleNamespace(describe=lambda x:{'n':len(x),'mean':mean(x)});folds=[[0,1,2],[3,4,5]];m=[[[1 if i==j else 0 for j in range(3)] for i in range(3)]]*2
        p=perm_test(fake,folds,[True]*6,m,m,1,True,99);self.assertEqual(p['results']['centered_minus_raw_mean_matched']['p_one_sided_nominal'],1.);self.assertEqual(p,perm_test(fake,folds,[True]*6,m,m,1,True,99));s=aggregate(fake,folds,m);self.assertEqual(s['array_to_rna']['top1_fraction'],1);self.assertEqual(s['chance_top1_uniform_gallery'],1/3)
    def test_gene_selection(self):
        def rk(x):
            a=sorted(range(len(x)),key=x.__getitem__);r=[0]*len(x)
            for j,i in enumerate(a):r[i]=j
            return r
        fake=types.SimpleNamespace(ranks=rk,describe=lambda x:({'n':len(x),'median':S.median(x)} if x else {'n':0}));a=[[i+j for j in range(8)] for i in range(10)];b=[[x if j<4 else -x for j,x in enumerate(row)] for row in a];f=split_folds([True]*10,2);s=gene_selection(fake,a,b,f,3,2,3);self.assertTrue(all(x['top_training_reliability']['test']['median']>.99 and x['bottom_training_reliability']['test']['median']<-.99 for x in s['folds']))

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--agreement',type=P.Path,default=locate(AGREEMENT))
    for k,v in PARENTS.items():ap.add_argument('--'+k,type=P.Path,default=locate(v))
    ap.add_argument('--matrix-dir',type=P.Path);ap.add_argument('--profiles',type=P.Path);ap.add_argument('--output',type=P.Path,default=P.Path.home()/(PREFIX+'_RUNS'));ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
        if not r.wasSuccessful():return 1
        if a.agreement.is_file() and all(getattr(a,k).is_file() for k in PARENTS):load_inputs(a);print('REAL_PARENT_CATALOG PASS')
        else:print('REAL_PARENT_CATALOG NOT_RUN')
        return 0
    a.output.mkdir(parents=True,exist_ok=True);run=P.Path(tempfile.mkdtemp(prefix=PREFIX+'_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_',dir=a.output));print('RUN_DIR:',run,flush=True)
    status={'status':'HOLD','parent_sha256':{**{k:v[1] for k,v in PARENTS.items()},'agreement':AGREEMENT[1]},'script_sha256':hashfile(P.Path(__file__)),'endpoint_lock':'HOLD','orthology_lock':'HOLD','independence_lock':'HOLD','no_network':True,'no_survival_modeling':True,'primary_seed':SEEDS[0],'sensitivity_seeds':SEEDS[1:],'steps':{}};err=[];step='INPUTS';(run/'SCRIPT.py').write_bytes(P.Path(__file__).read_bytes())
    try:
        old,ss,m,genes,maps,probes,strata,previous=load_inputs(a);status['steps'][step]='PASS';step='PAIR_MATRIX_RECHECK';pp,arr,rna=load_pair_matrices(a,old,ss,m,genes,strata);status['steps'][step]='PASS';step='HELDOUT_ANALYSIS';res,local=analyze(old,pp,arr,rna);dump(run/'LOCAL_QUERY_DIAGNOSTICS.json',local);dump(run/'HELDOUT_RESULTS.json',{'results':res,'design':'Post-R01 exploratory follow-up; fixed three stratified 5-fold donor splits; primary A04 all 71 seed 681341. Fold-specific gallery only; preprocessing means trained on other folds separately for each platform. Same folds for H02 and PDAC subset. No survival outcomes. Original matrices were already processed by providers; this does not validate their preprocessing prospectively. Repeated splits and gene sets not independent. Permutations nominal; blocked control coarse PDAC vs other, not full histology or batch.'});status['steps'][step]='PASS';status['status']='PASS_HELDOUT_MOLECULAR_EVIDENCE_HOLD_SURVIVAL_LOCKS'
    except Exception as e:
        status['steps'][step]='HOLD';msg=str(e);code=msg if len(msg)<100 and msg.isupper() and msg.replace('_','').isalnum() else 'SEE_LOCAL_ERRORS';err.append({'step':step,'type':type(e).__name__,'code':code});(run/'LOCAL_ERRORS.txt').write_text(repr(e));print(step,'HOLD',code,flush=True)
    status['errors']=len(err);status['evidence_sha256']={n:hashfile(run/n) for n in ['HELDOUT_RESULTS.json'] if (run/n).is_file()};dump(run/'SUMMARY.json',status);dump(run/'ERRORS.json',err)
    out=run/(run.name+'_review.zip')
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for n in ['SCRIPT.py','SUMMARY.json','ERRORS.json','HELDOUT_RESULTS.json']:
            if (run/n).is_file():z.write(run/n,n)
    print('REVIEW_ZIP:',out,flush=True);print('STATUS:',status['status'],flush=True);return 2 if err else 0
if __name__=='__main__':sys.exit(main())
