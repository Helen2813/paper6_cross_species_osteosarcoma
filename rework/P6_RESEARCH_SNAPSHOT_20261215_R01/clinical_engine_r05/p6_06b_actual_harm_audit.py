#!/usr/bin/env python3
"""Post-06B, preclinical descriptive audit of existing locked evaluation records.
No fitting, no recomputation of Uno from raw predictions, no 06C metrics.
"""
import argparse, csv, json, math, zipfile, collections
from pathlib import Path
import p6_06b_gate_support_audit as support

HARM=-.02

def rate(n,k,N):
    support.need(0<=k<=n<=N,'BAD_COUNTS')
    return dict(known=n,harm=k,observed=k/n if n else None,full_planned_bounds=[k/N,(k+N-n)/N])

def analyze(path):
    out=support.audit(path)
    groups=collections.defaultdict(list)
    with zipfile.ZipFile(path) as z:
        for line in z.read('REPLICATE_METRICS.jsonl').splitlines():
            obj=json.loads(line); m=obj['metrics']; a=m['confidence_action']; u=m['uno']
            support.need(m['status']=='PASS','UNEXPECTED_METRIC_STATUS')
            support.need((a in ('POS','NEG'))==(m['confidence_reason']=='TRANSFER'),'ACTION_REASON')
            support.need(a=='M0' or a==m['forced_sign'],'ACTION_SIGN')
            d0,ds,dg=(u[k] for k in ('M0_TUNED_RIDGE','M1_TRAIN_SIGN','M1_SIGN_CONF'))
            for v in (d0,ds,dg): support.available(v)
            if a!='M0':
                orient=u['M1_'+a]; support.available(orient)
                support.need(ds==orient==dg,'AUTHORIZED_SCORE_ROUTING')
            elif d0 is not None and dg is not None:
                support.need(d0==dg,'ABSTENTION_SCORE_ROUTING')
            groups[obj['row']['cell']].append((a,None if d0 is None or ds is None else ds-d0))
    for row in out['all_cells']:
        g=groups[row['cell']]; N=len(g)
        a=[d for action,d in g if action!='M0']; e=[d for d in a if d is not None]
        h=sum(d<=HARM for d in e); m=len(a)-len(e)
        support.need(len(a)==row['authorized'] and len(e)==row['authorized_evaluable'],'SUPPORT_DRIFT')
        row.update(harm_threshold=HARM,authorized_harm=h,authorized_missing_utility=m,
            P3a=rate(len(e),h,len(a)) if a else None,
            P3b=rate(N-m,h,N),
            common_gate_utility_support=sum(d is not None for _,d in g),
            P3b_common_gate_utility_rate=h/sum(d is not None for _,d in g))
    out['primary_10_40']=[r for r in out['all_cells'] if r['events'] in (10,40) and r['regime'] in ('R0','R2','R4','R5')]
    out['contrasts_descriptive']=[]
    for regime in ('R0','R2','R4','R5'):
        a,b=[r for r in out['primary_10_40'] if r['regime']==regime]
        def diff_bounds(key):
            l=a[key]['full_planned_bounds']; h=b[key]['full_planned_bounds']; return [h[0]-l[1],h[1]-l[0]]
        out['contrasts_descriptive'].append(dict(regime=regime,low=a['cell'],high=b['cell'],
            delta_conditional=b['P3a']['observed']-a['P3a']['observed'],conditional_missingness_bounds=diff_bounds('P3a'),
            delta_joint=b['P3b']['observed']-a['P3b']['observed'],joint_missingness_bounds=diff_bounds('P3b')))
    out['status']='PASS_HISTORICAL_GATE_SUPPORT_AND_HARM_EVIDENCE_ONLY'
    out['limitations']='Aggregate diagnostics of already inspected simulations. Historical evaluation uses budget training IPCW; clinical uses whole outer pool. Illustrative IID tails not clinical power, separate simulated cells not paired clinical folds. Conditional and joint observed denominators differ with missingness. No new fits or clinical data.'
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path);p.add_argument('--json',type=Path,required=True);p.add_argument('--tsv',type=Path,required=True);a=p.parse_args();r=analyze(a.archive)
    with a.json.open('x') as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    with a.tsv.open('x',newline='') as f:
        cols=['cell','regime','events','planned','authorized','authorized_evaluable','authorized_harm','authorized_missing_utility','authorized_rate_planned','expected_auth_eval_50','iid_illustrative_prob_at_least10_of50','common_gate_utility_support','conditional_harm','conditional_lower','conditional_upper','joint_harm','joint_lower','joint_upper','P3b_common_gate_utility_rate']; w=csv.DictWriter(f,fieldnames=cols,delimiter='\t');w.writeheader()
        for x in r['all_cells']:
            q={k:x[k] for k in cols if k in x}
            for label,key in [('conditional','P3a'),('joint','P3b')]:
                v=x[key]; q[label+'_harm']=v['observed'] if v else None;q[label+'_lower']=v['full_planned_bounds'][0] if v else None;q[label+'_upper']=v['full_planned_bounds'][1] if v else None
            w.writerow(q)
    print(r['status'])
if __name__=='__main__': main()
