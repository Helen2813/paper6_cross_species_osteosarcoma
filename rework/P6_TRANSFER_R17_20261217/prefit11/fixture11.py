"""Disposable full-shape synthetic files. Cannot satisfy production digests."""
from r11 import *
def build(root):
    root.mkdir()
    c=spec();c['pins']={}
    def save(n,obj):
        b=obj if isinstance(obj,bytes) else enc(obj)
        (root/n).write_bytes(b);c['pins'][n]=sha(b)
    raw=[]
    strata={x['stratum_id']:x for x in c['strata']}
    for st,count in [('S003',269),('S005',92),('S001',375)]:
        for i in range(count):
            e=i<26 or 45<=i<49 or 52<=i<54 or 58<=i<64
            raw.append(dict(strata[st],donor=f'FAKE{i:03d}',sample=f'SIM{i}',specimen=f'SPEC{i}',analysis=f'A{i}',
                primary_label=i<71,histology='Pancreatic Ductal Adenocarcinoma' if i<58 else 'OTHER',
                specimen_type='Primary tumour - solid tissue',vital_status='deceased' if e else 'alive',
                survival_raw=str(1+i),followup_raw=str(90-i),endpoint_flag='unknown' if i==70 else 'death_positive' if e else 'alive_positive'))
    save('LOCAL_PROFILE_EVIDENCE.json',raw)
    pairs,ids=reg.paired_roster(raw,{reg.key(s,reg.STRAT):s['stratum_id'] for s in c['strata']})
    save('LOCAL_PAIR_ROSTER.json',pairs)
    groups={k:pairs[:n] for k,n in zip(POPS,(70,58,52,45))}
    save('LOCAL_SOURCE_STRATA.json',dict(au_strict=[x['donor'] for x in pairs[:52]],au_both_reported=[x['donor'] for x in pairs[:45]]))
    plans={p:reg.au_plan(groups[p],p) for p in POPS[:2]}
    save('LOCAL_PAIR_BUDGET_REGISTRY.json',plans)
    for k in POPS[2:]:plans[k]=reg.au_subgroup_plans(groups['PDAC_58'],groups[k],plans['PDAC_58'],k)
    save('LOCAL_AU_STRATA_BUDGET_REGISTRY.json',plans)
    c['au']={k:reg.au_summarize(groups[k],plans[k]) for k in POPS}
    for k,m in c['mats'].items():
        genes=['G%06d'%(j if k=='R00' else j*2) for j in range(m['features'])]
        header='profile_id\t'+'\t'.join(genes)
        out=io.BytesIO();order=sorted(ids[m['name'][:4]],reverse=True)
        with gzip.GzipFile(fileobj=out,mode='wb',mtime=0) as f:
            f.write(header.encode()+b'\n')
            for i,key in enumerate(order):
                pattern=('\t'+str(i)+'\t'+str(i+1))*((len(genes)+1)//2)
                if len(genes)%2:pattern=pattern.rsplit('\t',1)[0]
                f.write((key+pattern+'\n').encode())
        b=out.getvalue();m.update(header=sha(header.encode()),sha256=sha(b),bytes=len(b))
        save(m['name']+'.tsv.gz',b)
    return c
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)/'input';out=Path(t)/'local';c=build(root)
        partial=process(root,out,c,True,1)
        req(partial['status']=='PARTIAL' and not list(out.glob('*.zip')),'EARLY_EXPORT')
        first=process(root,out,c,True)
        req(first['new']==399,'RESUME')
        again=process(root,out,c,True);req(again['new']==0 and again['lock']==first['lock'],'REPLAY')
        with zipfile.ZipFile(first['review']) as z:
            req(z.namelist()==['SUMMARY.json'] and b'FAKE' not in z.read('SUMMARY.json'),'EXPORT')
            print(json.dumps(dict(replayed=True,partial=partial,resumed=first['new'],new_on_verify=again['new'],report=json.loads(z.read('SUMMARY.json'))),indent=2))
