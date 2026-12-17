"""Identity replay from R01 and nested group replay from R04. See evidence.json."""
import collections,random,hashlib,json,math
KEYS=('project','type','donor','sample','specimen','analysis','gene_model','platform','normalization','assembly')
STRAT=('project','type','platform','gene_model','normalization','assembly')
def req(ok,reason):
    if not ok:raise ValueError(reason)
def key(r,keys=KEYS):return tuple(r[k] for k in keys)
def endpoint(r):
    v=r['vital_status'].strip().lower();e=1 if v=='deceased' else 0 if v=='alive' else None
    try:t=float(r['survival_raw'] if e==1 else r['followup_raw'] if e==0 else '')
    except (ValueError,TypeError):t=None
    if t is not None and (not math.isfinite(t) or t<=0):t=None
    return t,e,t is not None and e is not None and r['endpoint_flag'] in ('death_positive','alive_positive')
def paired_roster(raw,strata):
    req(len(raw)==len({key(r) for r in raw}),'DUPLICATE_PROFILE')
    by=collections.defaultdict(lambda:collections.defaultdict(list));ids=collections.defaultdict(set)
    for i,r in enumerate(sorted(raw,key=key),1):
        r=dict(r,profile_id='P%04d'%i,stratum=strata[key(r,STRAT)]);ids[r['stratum']].add(r['profile_id'])
        if r['project']=='PACA-AU' and r['primary_label']:by[r['donor']][r['type']].append(r)
    pairs=[]
    for donor,v in sorted(by.items()):
        pp=[(x,y) for x in v['exp_array'] for y in v['exp_seq'] if (x['sample'],x['specimen'])==(y['sample'],y['specimen'])]
        if not pp:continue
        req(len(pp)==1,'AMBIGUOUS_PAIR');a,b=pp[0]
        req(a['sample'] and a['specimen'] and (a['stratum'],b['stratum'])==('S003','S005'),'PAIR_PROVENANCE')
        req(endpoint(a)==endpoint(b),'PAIR_ENDPOINT_CONFLICT');t,e,clean=endpoint(a)
        pdac=all(r['histology']=='Pancreatic Ductal Adenocarcinoma' and r['specimen_type']=='Primary tumour - solid tissue' for r in (a,b))
        pairs.append(dict(donor=donor,array_profile=a['profile_id'],rna_profile=b['profile_id'],sample=a['sample'],specimen=a['specimen'],pdac=pdac,time=t,event=e,clean=clean))
    for k in ('donor','array_profile','rna_profile','sample','specimen'):req(len({r[k] for r in pairs})==len(pairs),'NONUNIQUE_PAIR_'+k.upper())
    return pairs,ids
require=req
AU_ROOT=681571; AU_BUDGETS=(10,20,40,80,150,"FULL_POOL")
def derive(*parts):return int.from_bytes(hashlib.sha256(json.dumps([AU_ROOT,*parts],separators=(',',':')).encode()).digest()[:8],'big')
def stratified(names,events,k,seed):
    req(len(names)==len(set(names)) and set(names)<=set(events),'BAD_SPLIT_INPUT');rng=random.Random(seed);out=[[] for _ in range(k)];offset=0
    for e in (0,1):
        v=sorted(n for n in names if events[n]==e);rng.shuffle(v)
        for j,n in enumerate(v):out[(offset+j)%k].append(n)
        offset=(offset+len(v))%k
    req(sorted(n for f in out for n in f)==sorted(names),'BAD_SPLIT_PARTITION');return [sorted(f) for f in out]
def au_plan(rows,label):
    req(len(rows)>=5 and all(r['clean'] and r['event'] in (0,1) for r in rows),'BAD_CANDIDATE_ENDPOINT')
    names=sorted(r['donor'] for r in rows);events={r['donor']:r['event'] for r in rows};req(len(names)==len(events),'DUPLICATE_DONOR');E=sum(events.values());C=len(names)-E;req(E>0 and C>0,'NO_EVENT_OR_CENSOR')
    out=[];seeds=[]
    for rep in range(10):
        seed=derive(label,'outer',rep);seeds.append(seed)
        for f,test in enumerate(stratified(names,events,5,seed)):
            pool=sorted(set(names)-set(test));ep=[n for n in pool if events[n]];cp=[n for n in pool if not events[n]];seed=derive(label,'budget',rep,f);seeds.append(seed);rng=random.Random(seed);rng.shuffle(ep);rng.shuffle(cp)
            for budget in AU_BUDGETS:
                b=budget if isinstance(budget,int) else len(ep);nc=min(len(cp),(2*b*C+E)//(2*E)) if isinstance(budget,int) else len(cp)
                reasons=[];train=[];inner=[];seed=derive(label,'inner',rep,f,budget);seeds.append(seed)
                if len(ep)<b:reasons.append('INSUFFICIENT_EVENTS')
                if not nc:reasons.append('NO_TRAIN_CENSORS')
                if not sum(events[n] for n in test) or all(events[n] for n in test):reasons.append('TEST_EVENT_OR_CENSOR_SUPPORT')
                if len(ep)>=b and nc and b:train=sorted(ep[:b]+cp[:nc]);inner=stratified(train,events,3,seed)
                if len(train)<8:reasons.append('RELIABILITY_OUTER_N_LT8')
                if not inner or any(len(train)-len(v)<6 or not v or not sum(events[n] for n in v) or not sum(events[n] for n in set(train)-set(v)) for v in inner):reasons.append('INNER_RELIABILITY_OR_EVENT_SUPPORT')
                req(not(set(train)&set(test)) and set(train)<=set(pool),'BUDGET_LEAKAGE')
                out.append(dict(rep=rep,fold=f,budget=budget,train=train,test=test,inner_validation=inner,pool_events=len(ep),pool_censors=len(cp),train_events=sum(events[n] for n in train),train_censors=sum(1-events[n] for n in train),reasons=reasons))
    req(len(seeds)==len(set(seeds)),'SEED_COLLISION');return out

def au_summarize(rows,plans):
    out={'donors':len(rows),'events':sum(r['event'] for r in rows),'censored':sum(1-r['event'] for r in rows),'folds_per_budget':50,'budgets':{}}
    for b in AU_BUDGETS:
        q=[r for r in plans if r['budget']==b];good=[r for r in q if not r['reasons']];out['budgets'][str(b)]={'necessary_support_folds':len(good),'all_fold_support':len(good)==50,'reasons':dict(collections.Counter(x for r in q for x in r['reasons'])),'training_pair_range':[min(len(r['train']) for r in good),max(len(r['train']) for r in good)] if good else None}
    return out
AU_STRICT='PDAC_SOURCE_STRICT_52'
AU_BOTH='PDAC_SOURCE_STRICT_BOTH_REPORTED_45'
def au_subgroup_plans(master,subset,master_plans,label):
    # Same test-fold membership as the original 58; preserve master candidate
    # event/censor random order, then restrict it. No re-seeding outer folds.
    names={r['donor'] for r in master};events={r['donor']:r['event'] for r in master}
    keep={r['donor'] for r in subset};require(len(names)==len(master) and len(keep)==len(subset) and keep<=names,'SUBGROUP_MEMBERSHIP')
    require(all(r['event']==events[r['donor']] and r['clean'] for r in subset),'SUBGROUP_ENDPOINT_CHANGED')
    E=sum(events[n] for n in keep);Cc=len(keep)-E;require(E>0 and Cc>0,'SUBGROUP_EVENT_CENSOR')
    out=[]
    fmaster=[r for r in master_plans if r['budget']=='FULL_POOL']
    require(len(fmaster)==50 and len({(r['rep'],r['fold']) for r in fmaster})==50,'MASTER_FOLD_COUNT')
    for f in fmaster:
        rep=f['rep'];fold=f['fold'];test=sorted(set(f['test'])&keep)
        master_pool=sorted(names-set(f['test']));require(set(f['train'])==set(master_pool),'MASTER_FULL_POOL')
        ep=[n for n in master_pool if events[n]];cp=[n for n in master_pool if not events[n]]
        rng=random.Random(derive('PDAC_58','budget',rep,fold));rng.shuffle(ep);rng.shuffle(cp)
        ep=[n for n in ep if n in keep];cp=[n for n in cp if n in keep];pool=set(ep+cp)
        require(set(test).isdisjoint(pool) and set(test)|pool==keep,'RESTRICTED_FOLD_PARTITION')
        for budget in AU_BUDGETS:
            b=budget if isinstance(budget,int) else len(ep)
            nc=min(len(cp),(2*b*Cc+E)//(2*E)) if isinstance(budget,int) else len(cp)
            reasons=[];train=[];inner=[]
            if len(ep)<b:reasons.append('INSUFFICIENT_EVENTS')
            if not nc:reasons.append('NO_TRAIN_CENSORS')
            if not sum(events[n] for n in test) or all(events[n] for n in test):reasons.append('TEST_EVENT_OR_CENSOR_SUPPORT')
            if len(ep)>=b and nc and b:
                train=sorted(ep[:b]+cp[:nc])
                inner=stratified(train,events,3,derive(label,'inner',rep,fold,budget))
            if len(train)<8:reasons.append('RELIABILITY_OUTER_N_LT8')
            if not inner or any(len(train)-len(v)<6 or not v or not sum(events[n] for n in v) or not sum(events[n] for n in set(train)-set(v)) for v in inner):reasons.append('INNER_RELIABILITY_OR_EVENT_SUPPORT')
            require(set(train)<=pool and not set(train)&set(test),'SUBGROUP_BUDGET_LEAKAGE')
            out.append(dict(rep=rep,fold=fold,budget=budget,train=train,test=test,inner_validation=inner,pool_events=len(ep),pool_censors=len(cp),train_events=sum(events[n] for n in train),train_censors=sum(1-events[n] for n in train),reasons=reasons))
    return out
