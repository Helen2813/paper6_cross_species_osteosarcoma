"""Candidate r06 clinical building blocks, no real-data entrypoint or execution approval.
Inputs must be curated and locked externally. No file access, network, R, or fit on import.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np

EPS = 1e-12
BUDGETS = (10,20,40,80,150)

class Hold(ValueError):
    """Invalid, incomplete, or unavailable evidence; never a successful abstention."""

def require(ok, reason):
    if not ok:
        raise Hold(reason)

def digest(b):
    return sha256(b).hexdigest()

def json_hash(obj):
    return digest(json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(',',':'), allow_nan=False).encode())

def text_id(s):
    return isinstance(s,str) and bool(s.strip()) and s==s.strip()

def ids(xs, *, unique=True):
    require(not isinstance(xs,(str,bytes)), 'HOLD_ID_SEQUENCE_REQUIRED')
    a=tuple(xs)
    require(all(text_id(s) for s in a),'HOLD_INVALID_ID')
    if unique: require(len(set(a))==len(a),'HOLD_DUPLICATE_ID')
    return a

def matrix(x, ncol=None):
    a=np.asarray(x,dtype=np.float64)
    require(a.ndim==2 and len(a)>0 and a.shape[1]>0,'HOLD_MATRIX_SHAPE')
    require(ncol is None or a.shape[1]==ncol,'HOLD_FEATURE_COUNT')
    require(np.isfinite(a).all(),'HOLD_NONFINITE_EXPRESSION')
    return a

def outcomes(time,event):
    t=np.asarray(time,dtype=np.float64); e=np.asarray(event)
    require(t.ndim==e.ndim==1 and len(t)==len(e)>0,'HOLD_OUTCOME_SHAPE')
    require(np.isfinite(t).all() and (t>0).all(),'HOLD_NONPOSITIVE_OR_NONFINITE_TIME')
    require(np.isin(e,[0,1]).all(),'HOLD_NONBINARY_EVENT')
    return t,e.astype(np.int64)

def seed_rng(seed):
    require(type(seed) is int and 0<=seed<2**64,'HOLD_SEED_NOT_UINT64')
    return np.random.Generator(np.random.PCG64(seed))

def readonly(x):
    x=np.array(x,copy=True); x.setflags(write=False); return x

def array_hash(x):
    a=np.ascontiguousarray(x)
    return json_hash({'shape':list(a.shape),'dtype':a.dtype.str,'bytes_sha256':digest(a.tobytes())})

@dataclass(frozen=True)
class HallmarkSpec:
    gmt_sha256: str
    order: tuple
    genes: tuple
    members: tuple  # tuple of tuples of canonical gene indices
    coverage: tuple # (pathway, unique reference, covered, raw reference tokens)
    @property
    def sha256(self):
        return json_hash({'gmt':self.gmt_sha256,'order':self.order,'genes':self.genes,
                          'members':self.members,'coverage':self.coverage})


def common_gene_universe(annotation_rosters):
    """Only frozen annotation rosters, never expression or outcomes."""
    require(isinstance(annotation_rosters,dict) and bool(annotation_rosters),'HOLD_NO_ANNOTATION_ROSTERS')
    require(all(text_id(k) for k in annotation_rosters),'HOLD_COHORT_ID')
    sets=[set(ids(v)) for v in annotation_rosters.values()]
    shared=sorted(set.intersection(*sets))
    require(bool(shared),'HOLD_EMPTY_COMMON_UNIVERSE')
    return tuple(shared)


def make_hallmark_spec(gmt_bytes,expected_gmt_sha256,expected_order,canonical_genes):
    """r06 §4; duplicate tokens deduplicated explicitly and recorded, duplicate names fail."""
    require(isinstance(gmt_bytes,bytes) and digest(gmt_bytes)==expected_gmt_sha256,'HOLD_GMT_SHA256')
    order=ids(expected_order); genes=ids(canonical_genes)
    require(len(order)==50 and all(x.startswith('HALLMARK_') for x in order),'HOLD_HALLMARK_50')
    refs={}; raw_counts={}
    for line in gmt_bytes.decode('utf-8').splitlines():
        fields=line.split('\t')
        require(len(fields)>=3,'HOLD_GMT_ROW')
        name=fields[0]
        require(text_id(name) and name not in refs,'HOLD_DUPLICATE_OR_INVALID_PATHWAY')
        ref=ids(fields[2:],unique=False)
        refs[name]=set(ref); raw_counts[name]=len(ref)
    require(set(refs)==set(order),'HOLD_GMT_PATHWAY_SET')
    lookup={g:i for i,g in enumerate(genes)}
    members=[]; cov=[]
    for name in order:
        ref=refs[name]; mapped=tuple(sorted(lookup[g] for g in ref if g in lookup))
        cov.append((name,len(ref),len(mapped),raw_counts[name]))
        require(len(mapped)>=10 and 2*len(mapped)>=len(ref),'HOLD_STRUCTURAL_COVERAGE:'+name)
        members.append(mapped)
    return HallmarkSpec(expected_gmt_sha256,order,genes,tuple(members),tuple(cov))

@dataclass(frozen=True)
class ProbeMap:
    probe_ids: tuple
    genes: tuple
    indices: tuple
    excluded: tuple
    @property
    def sha256(self):
        return json_hash({'probe_ids':self.probe_ids,'genes':self.genes,'indices':self.indices,'excluded':self.excluded})
    def transform(self, x, probe_ids):
        require(ids(probe_ids)==self.probe_ids,'HOLD_PROBE_ORDER')
        x=matrix(x,len(self.probe_ids))
        # purely within-row operation; no cohort-learned statistic.
        out=np.column_stack([np.median(x[:,idx],axis=1) for idx in self.indices])
        return matrix(out,len(self.genes))


def make_probe_map(probe_ids, mapping_rows, canonical_genes):
    """One-to-one probe annotation after upstream biological QC. Excluded probes logged.
    Input is the complete versioned annotation mapping for this measured feature roster.
    Duplicate identical rows are logged by caller's raw mapping hash; conflicting rows
    never contribute, even if only one alternative gene is in the common universe.
    """
    probes=ids(probe_ids); genes=ids(canonical_genes)
    universe=set(genes); by={p:set() for p in probes}
    for p,g in mapping_rows:
        require(p in by and text_id(g),'HOLD_INVALID_MAPPING_ROW')
        by[p].add(g)
    groups={g:[] for g in genes}; excluded=[]
    for i,p in enumerate(probes):
        gs=by[p]
        if len(gs)!=1:
            excluded.append((p,'AMBIGUOUS' if gs else 'UNMAPPED')); continue
        g=next(iter(gs))
        if g not in universe: excluded.append((p,'OUTSIDE_COMMON_UNIVERSE')); continue
        groups[g].append(i)
    require(all(groups.values()),'HOLD_COMMON_GENE_WITHOUT_UNIQUE_PROBE')
    return ProbeMap(probes,genes,tuple(tuple(groups[g]) for g in genes),tuple(excluded))

@dataclass(frozen=True)
class HallmarkTransform:
    spec: HallmarkSpec
    mean: np.ndarray
    sd: np.ndarray
    usable: tuple
    pathway_mean: np.ndarray
    pathway_sd: np.ndarray
    inactive: np.ndarray
    train_ids_sha256: str
    train_x_sha256: str
    mapping_sha256: str
    @property
    def sha256(self):
        return json_hash({'spec':self.spec.sha256,'mean':array_hash(self.mean),'sd':array_hash(self.sd),
            'usable':self.usable,'pathway_mean':array_hash(self.pathway_mean),'pathway_sd':array_hash(self.pathway_sd),
            'inactive':array_hash(self.inactive),'train_ids':self.train_ids_sha256,'train_x':self.train_x_sha256,
            'mapping':self.mapping_sha256})
    def transform(self,x,gene_ids):
        require(ids(gene_ids)==self.spec.genes,'HOLD_GENE_ORDER')
        x=matrix(x,len(self.spec.genes)); raw=[]
        for idx in self.usable:
            raw.append(mean_z_fixed_order(x,idx,self.mean,self.sd))
        raw=matrix(np.column_stack(raw),50)
        out=np.zeros_like(raw); act=~self.inactive
        out[:,act]=(raw[:,act]-self.pathway_mean[act])/self.pathway_sd[act]
        return matrix(out,50)
    def report(self):
        return {'transform_sha256':self.sha256,'spec_sha256':self.spec.sha256,'train_ids_sha256':self.train_ids_sha256,
                'mapping_sha256':self.mapping_sha256,'usable_gene_counts':[len(i) for i in self.usable],
                'inactive_pathways':[n for n,flag in zip(self.spec.order,self.inactive) if flag]}


def mean_z_fixed_order(x,indices,mu,sd):
    # Fixed summation sequence per row, independent of matrix strides/batch size.
    # Same arithmetic in fit and transform; no cross-row reduction.
    acc=np.zeros(len(x),dtype=np.float64)
    for i in indices:
        acc+=(x[:,i]-mu[i])/sd[i]
    return acc/len(indices)


def fit_hallmark(x_train,train_ids,gene_ids,spec,mapping_sha256):
    """No evaluation data or labels in this API. Canonical gene-level training rows only."""
    require(isinstance(spec,HallmarkSpec),'HOLD_SPEC_REQUIRED')
    require(ids(gene_ids)==spec.genes,'HOLD_GENE_ORDER')
    row_ids=ids(train_ids); x=matrix(x_train,len(spec.genes))
    require(len(row_ids)==len(x),'HOLD_TRAIN_ID_COUNT')
    require(isinstance(mapping_sha256,str) and len(mapping_sha256)==64 and all(c in '0123456789abcdef' for c in mapping_sha256),'HOLD_MAPPING_HASH')
    mu=x.mean(axis=0); sd=x.std(axis=0,ddof=0)
    require(np.isfinite(mu).all() and np.isfinite(sd).all(),'HOLD_GENE_MOMENTS')
    usable=[]; raw=[]
    for name,idx in zip(spec.order,spec.members):
        require(len(idx)==len(set(idx)) and all(type(i) is int and 0<=i<len(spec.genes) for i in idx),'HOLD_INVALID_MEMBERSHIP:'+name)
        u=tuple(i for i in idx if sd[i]>EPS)
        require(len(u)>=10,'HOLD_FOLD_VARIABILITY:'+name)
        usable.append(u); raw.append(mean_z_fixed_order(x,u,mu,sd))
    raw=matrix(np.column_stack(raw),50); pm=raw.mean(axis=0); ps=raw.std(axis=0,ddof=0)
    require(np.isfinite(pm).all() and np.isfinite(ps).all(),'HOLD_PATHWAY_MOMENTS')
    return HallmarkTransform(spec,readonly(mu),readonly(sd),tuple(usable),readonly(pm),readonly(ps),readonly(ps<=EPS),json_hash(row_ids),array_hash(x),mapping_sha256)

@dataclass(frozen=True)
class Identity:
    # Must be GLOBAL reconciled keys; no naive local-id comparisons.
    patient: str
    specimen: str
    component: str
    def validate(self):
        require(all(text_id(v) for v in (self.patient,self.specimen,self.component)), 'HOLD_UNRESOLVED_IDENTITY')

@dataclass(frozen=True)
class EligiblePatient:
    local_id: str
    identity: Identity
    event: int

@dataclass(frozen=True)
class Cohort:
    name: str
    lineage: str
    disease: str
    status: str
    linkage_complete: bool
    roster: tuple    # all available identities, including non-eligible patients
    eligible: tuple  # approved patient-level subset, one profile each
    evidence_sha256: str


def validate_cohort(c):
    require(all(text_id(v) for v in (c.name,c.lineage,c.disease)),'HOLD_INVALID_COHORT_ID')
    require(c.status=='ELIGIBLE' and c.linkage_complete is True,'HOLD_COHORT_NOT_CLEARED')
    require(isinstance(c.evidence_sha256,str) and len(c.evidence_sha256)==64 and all(s in '0123456789abcdef' for s in c.evidence_sha256),'HOLD_COHORT_EVIDENCE')
    require(bool(c.roster) and bool(c.eligible),'HOLD_EMPTY_ROSTER')
    for r in c.roster: r.validate()
    # A specimen may not point to multiple patients or linkage components.
    by_spec={}; by_patient={}
    for r in c.roster:
        by_spec.setdefault(r.specimen,set()).add((r.patient,r.component))
        by_patient.setdefault(r.patient,set()).add(r.component)
    require(all(len(v)==1 for v in by_spec.values()) and all(len(v)==1 for v in by_patient.values()),'HOLD_CONFLICTING_ROSTER_IDENTITY')
    ids([p.local_id for p in c.eligible]); ids([p.identity.patient for p in c.eligible]); ids([p.identity.specimen for p in c.eligible]); ids([p.identity.component for p in c.eligible])
    full=set(c.roster)
    require(all(p.identity in full for p in c.eligible),'HOLD_ELIGIBLE_NOT_IN_FULL_ROSTER')
    require(all(type(p.event) is int and p.event in (0,1) for p in c.eligible),'HOLD_EVENT_LABEL')
    E=sum(p.event for p in c.eligible); C=len(c.eligible)-E
    require(E>=50 and C>=10,'HOLD_EVENT_CENSOR_FLOOR')
    return E,C


def pair_registry(cohorts, clearance):
    """Explicit independent review of each unordered lineage pair is required.
    clearance maps sorted lineage-pair tuple to (status='CLEAR', evidence SHA256).
    Report all ordered pairs; a missing clearance never means zero overlap.
    No patient data should leave the local machine in a review package.
    """
    cs=tuple(cohorts); ids([c.name for c in cs]); rows=[]; statuses={}
    for c in cs:
        try: validate_cohort(c); statuses[c.name]='PASS'
        except Hold as e: statuses[c.name]=str(e)
    # Block ALL canonical alternatives of duplicate eligible lineage, not choose by outcome.
    eligible_lineages=[c.lineage for c in cs if statuses[c.name]=='PASS']
    dup={l for l in eligible_lineages if eligible_lineages.count(l)>1}
    for c in cs:
        if c.lineage in dup: statuses[c.name]='HOLD_MULTIPLE_CANONICAL_REPRESENTATIONS'
    for s in cs:
        for t in cs:
            if s.name==t.name: continue
            key=tuple(sorted((s.lineage,t.lineage))); ev=clearance.get(key)
            if statuses[s.name]!='PASS' or statuses[t.name]!='PASS': reason='HOLD_COHORT_ELIGIBILITY'
            elif s.disease!=t.disease: reason='SEPARATE_CROSS_TUMOUR_ARM'
            elif s.lineage==t.lineage: reason='HOLD_SHARED_LINEAGE'
            else:
                overlap=any({getattr(r,k) for r in s.roster}&{getattr(r,k) for r in t.roster} for k in ('patient','specimen','component'))
                if overlap: reason='HOLD_FULL_ROSTER_OVERLAP'
                elif not (isinstance(ev,tuple) and len(ev)==2 and ev[0]=='CLEAR' and isinstance(ev[1],str) and len(ev[1])==64 and all(x in '0123456789abcdef' for x in ev[1])): reason='HOLD_PAIR_CLEARANCE_MISSING'
                else: reason='PAIR_CANDIDATE'
            rows.append({'source':s.name,'target':t.name,'status':reason,'pair_clearance_sha256':ev[1] if reason=='PAIR_CANDIDATE' else None})
    # A source can serve a different target even if it itself lacks two sources.
    nsource={c.name:sum(r['target']==c.name and r['status']=='PAIR_CANDIDATE' for r in rows) for c in cs}
    for r in rows:
        if r['status']=='PAIR_CANDIDATE': r['status']='PAIR_CANDIDATE' if nsource[r['target']]>=2 else 'HOLD_TARGET_FEWER_THAN_TWO_SOURCES'
    return {'cohort_status':statuses,'pair_rows':rows,'admissible_source_counts':nsource,
            'status':'PREFIT_IDENTITY_EVIDENCE_ONLY_NOT_AUTHORIZATION'}


def strata_folds(row_ids,event,k,seed):
    """Explicit PCG64 stratified fold assignment, no data-dependent seed replacement."""
    names=ids(row_ids); e=np.asarray(event)
    require(e.shape==(len(names),) and np.isin(e,[0,1]).all(),'HOLD_STRATIFICATION_LABELS')
    require(type(k) is int and k>=2 and len(names)>=k,'HOLD_FOLD_COUNT')
    rng=seed_rng(seed); folds=[[] for _ in range(k)]
    for v in (0,1):
        # canonical patient ordering makes exact assignment invariant to input row order.
        group=sorted(n for n,y in zip(names,e) if y==v)
        order=rng.permutation(len(group))
        # deterministic stagger spreads remainder across folds
        offset=0 if v==0 else sum(e==0)%k
        for j,i in enumerate(order): folds[(j+offset)%k].append(group[int(i)])
    return tuple(tuple(sorted(f)) for f in folds)


def derived_seed(root,*parts):
    seed_rng(root) # validate explicit root
    return int.from_bytes(sha256(json.dumps([root,*parts],separators=(',',':')).encode()).digest()[:8],'big')


def split_budget_registry(cohort, root_seed):
    """r06 §3. Allocation only. No X or follow-up times accepted. Fixed design: 10x5, five budgets, 3 inner folds.
    New seed derivation candidate must be frozen before real use. Registry retains all 250 tasks.
    Metric support, fold gene coverage and fitting convergence are separate HOLD gates.
    """
    E,C=validate_cohort(cohort); names=tuple(sorted(p.local_id for p in cohort.eligible)); events={p.local_id:p.event for p in cohort.eligible}
    allrows=set(names); rows=[]; seeds=[]
    for rep in range(10):
        outerseed=derived_seed(root_seed,cohort.lineage,'outer',rep); seeds.append(outerseed)
        folds=strata_folds(names,[events[n] for n in names],5,outerseed)
        for f,test in enumerate(folds):
            pool=tuple(sorted(allrows-set(test))); es=sum(events[n] for n in test); cs=len(test)-es
            drawseed=derived_seed(root_seed,cohort.lineage,'budget',rep,f); seeds.append(drawseed); rng=seed_rng(drawseed)
            ep=[n for n in pool if events[n]]; cp=[n for n in pool if not events[n]]
            ep=[ep[int(i)] for i in rng.permutation(len(ep))]; cp=[cp[int(i)] for i in rng.permutation(len(cp))]
            for b in BUDGETS:
                innerseed=derived_seed(root_seed,cohort.lineage,'inner',rep,f,b); seeds.append(innerseed)
                gate_seed=derived_seed(root_seed,cohort.lineage,'gate',rep,f,b); seeds.append(gate_seed)
                want_c=(2*b*C+E)//(2*E); n_c=min(len(cp),want_c)
                test_ok=es>=1 and cs>=1
                reasons=[]
                if not test_ok: reasons.append('HOLD_TEST_EVENT_OR_CENSOR_SUPPORT')
                if len(ep)<b: reasons.append('HOLD_INSUFFICIENT_TRAIN_EVENTS')
                if n_c<1: reasons.append('HOLD_NO_BUDGET_CENSORS')
                training=tuple(sorted(ep[:b]+cp[:n_c])) if len(ep)>=b and n_c>=1 else ()
                inner=()
                if training:
                    inner=strata_folds(training,[events[n] for n in training],3,innerseed)
                    for v in inner:
                        nv=sum(events[n] for n in v); rest=set(training)-set(v)
                        # support of actual model objective and evaluator tested separately.
                        if not v or not rest or nv<1 or sum(events[n] for n in rest)<1:
                            reasons.append('HOLD_INNER_EVENT_SUPPORT'); break
                rows.append({'rep':rep,'fold':f,'budget':b,'outer_seed':outerseed,'budget_seed':drawseed,'inner_seed':innerseed,'gate_seed':gate_seed,
                    'test':test,'pool':pool,'training':training,'inner_validation':inner,'pool_events':len(ep),'pool_censors':len(cp),
                    'test_events':es,'test_censors':cs,'requested_censors':want_c,'actual_censors':n_c if training else None,'censor_cap':len(cp)<want_c,
                    'status':'HOLD' if reasons else 'ALLOCATION_READY_ONLY','reasons':reasons})
    require(len(seeds)==len(set(seeds)),'HOLD_DERIVED_SEED_COLLISION')
    feasible={str(b):all(r['status']=='ALLOCATION_READY_ONLY' for r in rows if r['budget']==b) for b in BUDGETS}
    return {'cohort':cohort.name,'eligible_E':E,'eligible_C':C,'root_seed':root_seed,'rows':rows,'allocation_feasible_all_folds':feasible,
            'status':'PREFIT_ALLOCATION_EVIDENCE_ONLY','sha256':json_hash(rows)}


def source_null_assignments(patient_ids,strata,seeds):
    """r06 §5.3: exactly 20 explicitly seeded bijections within documented strata.
    Output maps each recipient to the donor of BOTH time and event. No fitting.
    """
    names=ids(patient_ids); groups=tuple(strata); ss=tuple(seeds)
    require(len(groups)==len(names) and all(text_id(g) for g in groups),'HOLD_NULL_STRATA')
    require(len(ss)==20 and len(set(ss))==20,'HOLD_NULL_20_UNIQUE_SEEDS')
    grp={g:sorted(n for n,h in zip(names,groups) if h==g) for g in sorted(set(groups))}
    require(any(len(v)>1 for v in grp.values()),'HOLD_NO_EXCHANGEABLE_SOURCE_PAIRS')
    out=[]
    for i,seed in enumerate(ss):
        rng=seed_rng(seed); mapping={}
        for group in grp.values():
            donor=rng.permutation(len(group)); mapping.update({n:group[int(j)] for n,j in zip(group,donor)})
        out.append({'null_id':i+1,'seed':seed,'recipient_to_donor':mapping,'moved':sum(n!=v for n,v in mapping.items()),'sha256':json_hash(mapping)})
    # Identity permutations, if any, retained and logged; no replacing seeds.
    return out


def cohort_binding(c):
    """Identity/eligibility receipt; not evidence that asserted keys are truly reconciled."""
    validate_cohort(c)
    return json_hash({'name':c.name,'lineage':c.lineage,'disease':c.disease,'evidence':c.evidence_sha256,
      'roster':sorted((r.patient,r.specimen,r.component) for r in c.roster),
      'eligible':sorted((p.local_id,p.identity.patient,p.identity.specimen,p.identity.component,p.event) for p in c.eligible)})


def validate_source_binding(cohort,row_ids,event):
    validate_cohort(cohort); names=ids(row_ids); e=np.asarray(event)
    expect={p.local_id:p.event for p in cohort.eligible}
    require(set(names)==set(expect) and e.shape==(len(names),) and np.isin(e,[0,1]).all()
            and all(expect[n]==int(y) for n,y in zip(names,e)),'HOLD_SOURCE_ROSTER_BINDING')
    return cohort_binding(cohort)


def validate_budget_binding(cohort,registry,rep,fold,budget,row_ids,event):
    """Validate the design-level registry and the EXACT permitted learner row set."""
    recomputed=split_budget_registry(cohort,registry['root_seed'])
    require(registry['sha256']==json_hash(registry['rows'])==recomputed['sha256'] and
            registry['cohort']==cohort.name and registry['allocation_feasible_all_folds']==recomputed['allocation_feasible_all_folds'],
            'HOLD_SPLIT_REGISTRY_BINDING')
    require(budget in BUDGETS and recomputed['allocation_feasible_all_folds'][str(budget)],'HOLD_BUDGET_NOT_ALL_FOLD_FEASIBLE')
    rr=[r for r in recomputed['rows'] if (r['rep'],r['fold'],r['budget'])==(rep,fold,budget)]
    require(len(rr)==1 and rr[0]['status']=='ALLOCATION_READY_ONLY','HOLD_SPLIT_TASK')
    row=rr[0]; names=ids(row_ids); e=np.asarray(event); expect={p.local_id:p.event for p in cohort.eligible}
    require(names==row['training'] and e.shape==(len(names),) and np.isin(e,[0,1]).all()
            and all(expect[n]==int(y) for n,y in zip(names,e)),'HOLD_BUDGET_ROSTER_BINDING')
    return row


def validate_transfer_arm(cohorts,clearance,target,source_names,arm):
    """Hard full-roster gate; ensemble must use the whole fixed admitted source pool."""
    reg=pair_registry(cohorts,clearance); allowed=tuple(sorted(r['source'] for r in reg['pair_rows']
                          if r['target']==target and r['status']=='PAIR_CANDIDATE'))
    names=ids(source_names)
    require(arm in ('SINGLE','EQUAL_ENSEMBLE') and len(allowed)>=2,'HOLD_TRANSFER_ARM')
    if arm=='SINGLE': require(len(names)==1 and names[0] in allowed,'HOLD_UNAPPROVED_SOURCE')
    else:
        require(tuple(sorted(names))==allowed,'HOLD_INCOMPLETE_ENSEMBLE')
        by={c.name:c for c in cohorts}
        for i,n in enumerate(names):
            for m in names[i+1:]:
                a,b=by[n],by[m]; ev=clearance.get(tuple(sorted((a.lineage,b.lineage))))
                require(a.lineage!=b.lineage and not any({getattr(r,k) for r in a.roster}&{getattr(r,k) for r in b.roster} for k in ('patient','specimen','component')),
                        'HOLD_ENSEMBLE_SOURCE_OVERLAP')
                require(isinstance(ev,tuple) and len(ev)==2 and ev[0]=='CLEAR' and isinstance(ev[1],str) and len(ev[1])==64 and all(c in '0123456789abcdef' for c in ev[1]),
                        'HOLD_ENSEMBLE_SOURCE_CLEARANCE')
    return allowed
